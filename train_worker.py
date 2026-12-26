"""Isolated GPU worker for Qwen3.5 text-only adapter training and inference."""
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter

os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false",USE_HUB_KERNELS="NO")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model

MODEL="Qwen/Qwen3.5-2B"
GUIDE=("Return only one JSON object of numeric Blender controls for the instruction and estimated map means. "
       "Use roughness and metalness in [0,1], normal_strength in [0,1.5], color_gain in [0.55,1.35], "
       "height and coat_weight in [0,1], coat_roughness in [0.05,0.60]. Include every key.")


def prefix(tokenizer,inputs):
    messages=[{"role":"system","content":GUIDE},
              {"role":"user","content":json.dumps(inputs,ensure_ascii=False,separators=(',',':'))}]
    text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=tokenizer.encode(text,add_special_tokens=False)
    if len(ids)>512:
        raise ValueError("Shorten this example's instruction. The adapter supports 512 input tokens.")
    return ids


def prepare(tokenizer,row):
    head=prefix(tokenizer,row["input"])
    output={k:round(v,4) for k,v in row["output"].items()}
    tail=tokenizer.encode(json.dumps(output,separators=(',',':')),add_special_tokens=False)+[tokenizer.eos_token_id]
    return (torch.tensor([head+tail],device="cuda"),torch.tensor([[-100]*len(head)+tail],device="cuda"))


def adapted(base):
    settings=LoraConfig(task_type="CAUSAL_LM",target_modules=["q_proj","v_proj"],r=8,lora_alpha=16,
                        lora_dropout=.05,bias="none")
    return get_peft_model(base,settings)


def optimize(base,tokenizer,folder):
    data=json.loads((folder/"dataset.json").read_text(encoding='utf-8'))
    train=[prepare(tokenizer,r) for r in data["train"]]
    valid=[prepare(tokenizer,r) for r in data["validation"]]
    model=adapted(base)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.print_trainable_parameters()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1.e-4)
    loss=[]
    for epoch in range(3):
        model.train()
        random.shuffle(train)
        total=0.0
        start=perf_counter()
        for x,y in train:
            optimizer.zero_grad(set_to_none=True)
            cost=model(input_ids=x,labels=y,use_cache=False).loss
            if not torch.isfinite(cost):
                raise ValueError("Training diverged. No adapter was activated.")
            cost.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
            optimizer.step()
            total+=cost.item()
        model.eval()
        with torch.inference_mode():
            val=sum(model(input_ids=x,labels=y,use_cache=False).loss.item() for x,y in valid)
        loss.append(dict(epoch=epoch+1,train=total/len(train),validation=val/len(valid),
                         seconds=round(perf_counter()-start,3),allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print(loss[-1],flush=True)
    model.save_pretrained(str(folder/"adapter"),safe_serialization=True)
    (folder/"loss.json").write_text(json.dumps(loss,indent=2,allow_nan=False),encoding='utf-8')


@torch.inference_mode()
def predict(base,tokenizer,folder):
    data=json.loads((folder/"adapter-input.json").read_text(encoding="utf-8"))
    model=PeftModel.from_pretrained(base,data["adapter"],is_trainable=False)
    model.eval()
    ids=prefix(tokenizer,data["input"])
    x=torch.tensor([ids],device="cuda")
    result=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=190,
                          do_sample=False,pad_token_id=tokenizer.eos_token_id,use_cache=True)
    answer=result[0,len(ids):]
    text=tokenizer.decode(answer,skip_special_tokens=True).strip()
    output=dict(response=text,input_tokens=len(ids),output_tokens=len(answer))
    (folder/"adapter-result.json").write_text(json.dumps(output,indent=2),encoding="utf-8")


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training worker needs a CUDA GPU with bfloat16 support.")
    random.seed(42)
    torch.manual_seed(42)
    mode=sys.argv[1]
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True,
                                              attn_implementation="sdpa",device_map={"":"cuda:0"})
    if mode=="--check":
        # Read-only compatibility check. The temporary untrained adapter is never saved.
        sample=prefix(tokenizer,{"instruction":"Satin leather"})
        model=adapted(base)
        model.eval()
        x=torch.tensor([sample],device="cuda")
        with torch.inference_mode():
            logits=model(input_ids=x,use_cache=False).logits
            assert torch.isfinite(logits).all()
            generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=2,
                                     do_sample=False,pad_token_id=tokenizer.eos_token_id,use_cache=True)
            assert generated.shape[1] > x.shape[1]
        assert any("q_proj.lora_A" in name for name,_ in model.named_parameters())
        assert any("v_proj.lora_A" in name for name,_ in model.named_parameters())
        print(type(base).__name__,torch.cuda.get_device_name(0),len(sample),"tokens. Check passed.")
    elif mode=="train":
        optimize(base,tokenizer,Path(sys.argv[2]))
    elif mode=="predict":
        predict(base,tokenizer,Path(sys.argv[2]))
    else:
        raise ValueError("Choose --check, train or predict.")


if __name__=="__main__":
    main()
