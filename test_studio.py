"""Run with python -m unittest -v. No model or Blender processes are required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pydantic import ValidationError

import engine
import pipeline
import projects as ps
import advisor
import benchmark
import guidance
import references
import workflows
from runtime import dump, load, token_usage


class StudioTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for module,key,subdir in [(ps,"DATA",""),(ps,"PROJECTS","projects"),(ps,"CACHE","cache"),
                                   (engine,"JOBS","runs"),(references,"EXAMPLES","examples"),
                                   (references,"CACHE","cache")]:
            stub=patch.object(module,key,self.root/subdir)
            stub.start()
            self.addCleanup(stub.stop)
        self.p=ps.read_project("marble")

    def test_relative_and_absolute_requests_are_distinct(self):
        p=ps.read_project("leather")
        for prompt,target in (("Roughness 20% higher",.456),("Roughness 20% lower",.304),
                              ("Increase roughness by 20%",.456),("Set roughness to 20%",.2)):
            p.prompt=prompt
            g=guidance.requirements(p,"Leather")
            self.assertAlmostEqual(guidance.enforce(p.surface,g)[0].roughness,target,msg=prompt)

    def test_negative_instructions_and_directional_detail(self):
        p=ps.read_project("leather")
        p.prompt="Make the leather matte, not metallic. Don't remove the clear coat."
        g=guidance.requirements(p,"Leather")
        self.assertEqual(g["category"],"Leather")
        candidate=p.surface.model_copy(update={"coat_weight":0,"metalness":1})
        mat,_=guidance.enforce(candidate,g)
        self.assertEqual(mat.coat_weight,p.surface.coat_weight)
        self.assertEqual(mat.metalness,0)
        p.prompt="Remove the clear coat."
        self.assertEqual(guidance.enforce(p.surface,guidance.requirements(p,""))[0].coat_weight,0)
        for verb,weak in [("Reduce",True),("Increase",False),("Keep",False)]:
            p.prompt=verb+" the grain detail."
            rule=guidance.requirements(p,"")
            for strength in [.25,1.25]:
                proposed=p.surface.model_copy(update={"normal_strength":strength})
                checks=guidance.finish_checks(proposed,rule)
                self.assertTrue(checks)
                self.assertEqual(all(checks.values()),weak==(strength<.5))

    def test_normal_slider_does_not_erase_bump_map(self):
        p=ps.read_project("leather")
        heights=[]
        for n in (0,1.5):
            folder=self.root/f"bake-{n}"
            ps.bake(p,p.surface.model_copy(update={"normal_strength":n,"height":1}),folder,128)
            with Image.open(folder/"height.png") as im:
                heights.append(np.array(im))
        self.assertGreater(np.ptp(heights[0]),0)
        np.testing.assert_array_equal(heights[0],heights[1])

    def test_timeout_does_not_report_free_embedding(self):
        report={"models":{advisor.EMBED:"test"}}
        with patch.object(advisor,"api",side_effect=TimeoutError("Nomic did not respond")):
            with self.assertRaises(TimeoutError):
                references.vector_scores("test",["text"],report)
        self.assertIsNone(report["embedding_input_tokens"])

    def test_manual_plan_and_retrieval_override(self):
        p=ps.read_project("leather")
        p.mode="B2"
        p.lock[1]=True
        example=self.save_example(p,p.prompt,"Leather")
        def answer(plan):
            self.assertEqual(plan["locked"]["metalness"],0)
            if plan["guidance"]["category"]=="Leather":
                self.assertIn(example.id,[e["id"] for e in plan["examples"]])
                return dict(action="replan",category="Metal",exclude=[example.id])
            self.assertFalse(plan["examples"])
            return dict(action="apply",material=dict(plan["proposed"],roughness=.67,metalness=1))
        with patch.object(advisor,"ensure_models",return_value={}), \
             patch.object(references,"vector_scores",side_effect=lambda q,d,r:[.85]*len(d)), \
             patch.object(engine,"decision",return_value=(p.surface,"proposed","apply_material")):
            path=engine.run_job("suggest",p,{},lambda _:None,answer)
            info=load(path/"metrics.json")
            self.assertEqual(info["manual_overrides"],{"roughness":.67})
            self.assertEqual(info["category_override"],"Metal")
            self.assertEqual(info["excluded_examples"],[example.id])
            self.assertEqual((p.surface.roughness,p.surface.metalness),(.67,0))
            history=p.stack.copy()
            path=engine.run_job("suggest",p,{},lambda _:None,lambda plan:dict(action="cancel"))
            self.assertEqual(load(path/"metrics.json")["status"],"cancelled")
            self.assertEqual(history,p.stack)

    def test_failed_review_keeps_a_valid_render(self):
        p=ps.read_project("leather")
        p.prompt="Keep the current material."
        for exc in (ValueError("Bad tool reply"),TimeoutError("Review timed out")):
            with patch.object(advisor,"ensure_models",return_value={}), \
                 patch.object(references,"vector_scores",side_effect=lambda q,d,r:[.85]*len(d)), \
                 patch.object(engine,"decision",side_effect=[(p.surface,"initial","apply_material"),exc]), \
                 patch.object(engine,"bake"),patch.object(engine,"render",return_value=self.root/"preview.png"):
                path=engine.run_job("suggest",p,{},lambda _:None)
                info=load(path/"metrics.json")
                self.assertEqual(info["status"],"complete")
                self.assertIn(str(exc),info["review_error"])
                self.assertEqual(info["selected_pass"],1)
                self.assertEqual(info["revisions"],0)

    def test_study_preserves_raters_and_counts_pending_runs(self):
        folder=self.root/"study"
        folder.mkdir()
        plan=[dict(id=f"id{i}",method="B4",task=i+1,repetition=1,seed=42,request="Wet") for i in range(3)]
        dump(folder/"plan.json",plan)
        for i in range(2):
            job=folder/"runs"/plan[i]["id"]/"job"
            (job/"export").mkdir(parents=True)
            for path in (job/"source.png",job/"export"/"preview.png"):
                Image.new("RGB",(64,64)).save(path)
            dump(job/"metrics.json",dict(method="B4",workflow_version=3,status="running" if i else "complete",
                 elapsed_s=11,valid_export=not i,stages=[],turns=[],comparison_error="CUDA out of memory"))
        result=benchmark.summarize(folder)["B4"]
        self.assertEqual((result["planned"],result["attempts"],result["pending"]),(3,1,2))
        self.assertEqual((result["oom_incidents"],result["oom_failures"]),(1,0))
        self.assertEqual(result["valid_rate"],1)
        self.assertAlmostEqual(result["completion_rate"],1/3)
        template=folder/"review"/"blank_ratings.csv"
        text=template.read_text(encoding="utf-8-sig").replace("Wet,,,,","Wet,4,5,4,saved")
        self.assertIn("saved",text)
        template.write_text(text,encoding="utf-8-sig")
        for person,score in [("R1",4),("R2",2)]:
            trial=benchmark.next_rating(folder,person)
            self.assertNotIn("method",trial)
            key=trial["id"]
            answer=dict(id=key,scores=[score,3,5])
            self.assertIsNone(benchmark.next_rating(folder,person,answer)["id"])
            with self.assertRaises(ValueError):
                benchmark.next_rating(folder,person,answer)
        benchmark.summarize(folder)
        benchmark.summarize(folder)
        self.assertEqual(template.read_text(encoding="utf-8-sig"),text)
        stats=benchmark.human_summary(folder)
        self.assertEqual((stats["reviewers"],stats["trials"]),(2,1))
        self.assertEqual(stats["methods"]["B4"]["scores"],[3,3,5])
        with self.assertRaises(ValueError):
            benchmark.next_rating(folder,"../other")
        partial=folder/"ratings"/"third.csv"
        benchmark.table(partial,benchmark.RATING_FIELDS,[{"id":"id0","comment":"prior comment"},
                       {"id":"id1","requested_edit":"Damp","instruction_1_5":"4"}])
        benchmark.next_rating(folder,"third",{"id":"id0","scores":[3,4,4]})
        rows=benchmark.rating_records(folder,"third")
        self.assertEqual(rows["id0"]["comment"],"prior comment")
        self.assertEqual(rows["id1"]["instruction_1_5"],"4")

    def test_reference_view_reused_only_within_the_same_review(self):
        class Job:
            path=self.root
        jobs=[]
        def fake_render(args,*other):
            job=load(args[-1])
            out=Path(job["out"])
            jobs.append(job["include_before"])
            if job["include_before"]:
                (out/"before.png").write_bytes(b"original reference")
            (out/"preview.png").write_bytes(b"edited render")
        with patch.object(engine,"blender_path",return_value="blender"), \
             patch.object(engine,"subprocess_log",side_effect=fake_render),patch.object(engine,"contact_sheet"):
            for name in ["pass-0","pass-1","pass-2","other"]:
                out=self.root/name
                out.mkdir()
                engine.render(Job(),self.p,self.p.surface,out)
                self.assertEqual((out/"before.png").read_bytes(),b"original reference")
        self.assertEqual(jobs,[True,False,False,True])

    def test_resume_skips_completed_trials_and_uses_frozen_snapshot(self):
        examples=self.root/"examples"
        examples.mkdir(exist_ok=True)
        path=examples/"sample.png"
        path.write_bytes(self.p.source.read_bytes())
        trials=[dict(file=path.name,method="B1",task=1,repetition=i,request="Wet",texture="test",
                     seed=41+i,sha256=ps.sha256(path)) for i in (1,2)]
        snapshot=dict(rules=[{"text":"Original frozen rule"}],examples=[])
        done=[]
        def fake_run(file,request,method,*,out,seed,snapshot,progress):
            self.assertEqual(snapshot["rules"][0]["text"],"Original frozen rule")
            done.append(seed)
            job=out/"job"
            (job/"export").mkdir(parents=True)
            for dest in (job/"source.png",job/"export"/"preview.png"):
                dest.write_bytes(file.read_bytes())
            dump(job/"metrics.json",dict(method=method,status="complete",valid_export=True,
                                        stages=[],turns=[],elapsed_s=1,workflow_version=3))
        with patch.object(benchmark,"ROOT",self.root),patch.object(benchmark,"chord_root",return_value=self.root), \
             patch.object(benchmark,"plan",return_value=trials) as plan, \
             patch.object(benchmark,"study_corpus",return_value=snapshot) as corpus, \
             patch.object(benchmark,"warm_vectors",return_value={"models":{"model":"fixed"}}), \
             patch.object(benchmark,"remaster",side_effect=fake_run):
            benchmark.execute(lambda _:None,stop=lambda:len(done)==1)
            folder=next((self.root/"evaluation").iterdir())
            self.assertEqual(load(folder/"state.json")["status"],"paused")
            self.assertEqual(load(folder/"summary.json")["B1"]["pending"],1)
            self.assertEqual(done,[42])
            result=benchmark.execute(lambda _:None,resume=folder.name)
            self.assertEqual(done,[42,43])
            self.assertEqual(result["B1"]["valid_exports"],2)
            self.assertEqual(load(folder/"state.json")["status"],"complete")
            plan.assert_called_once()
            corpus.assert_called_once()

    def test_resource_report_separates_retries_from_archived_work(self):
        from study_report import resource_totals
        rows=[dict(elapsed_s="6.1",total_tokens="17",embedding_input_tokens="11")]
        prep=[{"embedding_input_tokens":20},{"embedding_input_tokens":4}]
        archived=[{"turns":[dict(input_tokens=8,output_tokens=3)]}]
        summary=resource_totals(rows,prep,archived)
        self.assertEqual(summary["trial_seconds"],6.1)
        self.assertEqual(summary["trial_qwen"],17)
        self.assertEqual(summary["trial_nomic"],11)
        self.assertEqual(summary["setup_nomic"],24)
        self.assertEqual(summary["interrupted_qwen"],11)
        rows[0]["total_tokens"]=""
        self.assertIsNone(resource_totals(rows,prep,archived)["trial_qwen"])

    def test_matched_time_and_token_changes(self):
        from study_report import paired
        def row(key,task,seed,time,tokens,valid="True"):
            return dict(method=key,task=task,seed=seed,elapsed_s=time,total_tokens=tokens,valid_export=valid)
        rows=[row("B1",1,42,"5","0"),row("B1",1,43,"3","4"),row("B2",1,43,"13","7"),
              row("B1",2,42,"4","5"),row("B2",2,42,"6",""),row("B2",1,42,"3","1","False")]
        self.assertEqual(paired(rows,"B1","B2","elapsed_s"),(2,6))
        self.assertEqual(paired(rows,"B1","B2","total_tokens"),(1,3))

    def test_parameters_are_bounded(self):
        for invalid in ([.5,1], [2,0,1,1,.5,0,.2], [0,0,1,float("nan"),0,0,.2]):
            with self.assertRaises((ValueError,ValidationError)):
                ps.Surface.values(invalid)
        with self.assertRaises(ValueError):
            ps.read_project("../outside")

    def test_locked_settings_survive_suggestions(self):
        self.p.lock[1]=True
        updated=engine.respect_locks(self.p,ps.Surface.values(ps.PRESETS[2][1]))
        self.assertEqual(updated.metalness,0)
        self.assertEqual(updated.roughness,.36)

    def test_saved_history_and_limit(self):
        class Job:
            path=Path("mock")
        self.p.shape=2
        for n in range(65):
            engine.add_version(self.p,self.p.surface,str(n),Job(),False)
        recovered=ps.read_project("marble")
        self.assertEqual(len(recovered.stack),60)
        self.assertEqual(recovered.at,59)
        self.assertEqual(recovered.shape,2)
        self.assertTrue(recovered.stack[0].title.startswith("Sample"))
        self.assertEqual(recovered.stack[59].title,"64")

    def test_uniform_and_masked_maps(self):
        self.p.save()
        self.p.rough="uniform"
        mask=self.root/"mask.png"
        Image.new("L",(64,64),255).save(mask)
        ps.set_mask(self.p,mask)
        folder=self.root/"maps"
        result=ps.bake(self.p,ps.Surface.values(ps.PRESETS[2][1]),folder,128)
        self.assertEqual(result["pixels"],[128,128])
        self.assertAlmostEqual(result["metalness_mean"],.97,places=4)
        self.assertEqual(len(list(folder.glob("*.png"))),5)
        with Image.open(folder/"roughness.png") as im:
            self.assertEqual(np.ptp(np.array(im)),0)
        with Image.open(folder/"height.png") as im:
            self.assertEqual(im.mode,"I;16")

    def save_example(self, p, caption, category="Stone", rating=5):
        note=references.describe(p,caption,category,rating)
        references.save(note,p.source,p.source)
        return note

    def test_only_approved_enabled_examples_are_used(self):
        self.assertFalse(references.corpus()["examples"])
        example=self.save_example(self.p,"Satin stone")
        self.save_example(self.p,"Satin stone")
        self.assertEqual(len(references.records()),1)
        self.assertEqual(references.library()["active"],1)
        references.set_enabled(example.id,False)
        self.assertFalse(references.corpus()["examples"])
        references.set_enabled(example.id,True)
        self.assertEqual(references.corpus()["examples"][0]["material"],self.p.surface.model_dump())
        self.save_example(self.p,"Satin stone",rating=3)
        self.assertFalse(references.corpus()["examples"])
        with self.assertRaises(ValueError):
            self.save_example(self.p,"   ")
        with self.assertRaises(ValueError):
            self.save_example(self.p,"Test",rating=6)
        with self.assertRaises(ValueError):
            references.set_enabled("../outside", False)

    def test_preview_only_reused_when_scene_matches(self):
        class Stub:
            path=engine.JOBS/"fake"
        Stub.path.mkdir(parents=True)
        folder=Stub.path/"pass-0"
        folder.mkdir()
        note=references.describe(self.p,"Dry stone","Stone",5)
        dump(Stub.path/"metrics.json",dict(note.model_dump(),project_id=self.p.id,status="complete",
                                         preview="pass-0/comparison.png"))
        (folder/"preview.png").write_bytes(self.p.source.read_bytes())
        self.assertEqual(engine.matching_preview(self.p,note),folder/"preview.png")
        with patch.object(engine,"render") as render:
            engine.approve(self.p,"Dry stone","Stone",5,lambda _:None)
            render.assert_not_called()
        self.p.angle+=1
        self.assertIsNone(engine.matching_preview(self.p,references.describe(self.p,"Dry stone","Stone",5)))
        self.p.angle-=1
        self.p.stack[0].v[0]=.7
        self.assertIsNone(engine.matching_preview(self.p,references.describe(self.p,"Dry stone","Stone",5)))

    def test_study_filters_held_out_pixels_and_freezes_library(self):
        a=self.save_example(self.p,"Dry stone")
        b=self.save_example(ps.read_project("leather"),"Wet satin","Leather")
        copy=self.root/"renamed.png"
        with Image.open(self.p.source) as im:
            im.save(copy,compress_level=1)
        self.assertEqual(a.texture,references.texture_key(copy))
        trials=[{"texture":references.texture_key(copy)}]
        snapshot=benchmark.study_corpus(trials,"full")
        self.assertEqual([r["id"] for r in snapshot["examples"]],[b.id])
        self.assertFalse(benchmark.study_corpus(trials,"notes")["examples"])
        references.set_enabled(b.id,False)
        self.assertEqual(len(snapshot["examples"]),1)

    def test_study_filters_jpeg_derivatives(self):
        self.save_example(self.p,"Test marble")
        keep=self.save_example(ps.read_project("leather"),"Wet satin","Leather")
        examples=self.root/"examples"
        examples.mkdir(exist_ok=True)
        path=examples/"recompressed.jpg"
        with Image.open(self.p.source) as im:
            im.resize((512,512)).save(path,quality=81)
        self.assertNotEqual(references.texture_key(path),references.texture_key(self.p.source))
        trials=[{"file":path.name,"texture":references.texture_key(path)}]
        with patch.object(benchmark,"chord_root",return_value=self.root):
            snapshot=benchmark.study_corpus(trials,"full")
        self.assertEqual([r["id"] for r in snapshot["examples"]],[keep.id])

    def test_migrate_older_projects_and_labels(self):
        state=self.p.model_dump()
        state.pop("workflow_version")
        self.p.folder.mkdir(parents=True)
        for old, expected in [("B2","B4"),("B1","B1"),("retired","B4")]:
            state["mode"]=old
            dump(self.p.folder/"project.json",state)
            restored=ps.read_project(self.p.id)
            self.assertEqual(restored.mode,expected)
            self.assertEqual(restored.stack,self.p.stack)
        self.p.mode="B2"
        self.p.save()
        self.assertEqual(ps.read_project(self.p.id).mode,"B2")
        self.assertIn("Earlier",workflows.label({"method":"B2"}))
        self.assertIn("RAG",workflows.label({"method":"B2","workflow_version":2}))

    def test_intent_constraints_and_negation(self):
        p=ps.read_project("leather")
        g=guidance.requirements(p,"Leather")
        self.assertEqual(g["category"],"Leather")
        adjusted,changes=guidance.enforce(p.surface,g)
        self.assertEqual(adjusted.color_gain,.95)
        self.assertEqual(len(changes),1)
        self.assertEqual(guidance.enforce(adjusted,g),(adjusted,[]))
        self.assertNotIn("darken",guidance.intents("Keep the dark gaps. Don't make it darker."))
        self.assertNotIn("polish",guidance.intents("Less glossy please"))
        p.prompt="Make it look like a metallic wall. Set roughness to 25%, coat roughness to .12."
        g=guidance.requirements(p,"Leather")
        self.assertEqual(g["category"],"Metal")
        adjusted,_=guidance.enforce(p.surface,g)
        self.assertEqual((adjusted.roughness,adjusted.coat_roughness),(.25,.12))
        self.assertGreaterEqual(adjusted.metalness,.85)
        p.lock[1]=True
        g=guidance.requirements(p,"Leather")
        self.assertTrue(g["warnings"])
        self.assertEqual(guidance.enforce(p.surface,g)[0].metalness,0)
        p.prompt="Use roughness 1.8"
        with self.assertRaises(ValueError):
            guidance.requirements(p,"Leather")

    def test_hybrid_retrieval(self):
        p=ps.read_project("leather")
        good=self.save_example(p,"Wet leather, dark satin","Leather")
        self.save_example(p,"Dry leather","Leather")
        self.save_example(p,"Wet concrete","Stone")
        report={"guidance":guidance.requirements(p,"Leather"),"estimated":good.estimated}
        with patch.object(references,"vector_scores",side_effect=lambda q,docs,r:[.85]*len(docs)):
            references.retrieve(p,report)
        self.assertEqual([r["id"] for r in report["examples"]],[good.id])
        ids=[r["id"] for r in report["retrieved"]]
        self.assertIn("wet-film",ids)
        self.assertIn("base-color",ids)
        self.assertTrue(references.incompatible({"matte"},{"wet"}))
        self.assertFalse(references.incompatible({"darken"},{"darken","brighten"}))
        self.assertNotIn("matte",ids)
        self.assertNotIn("polish",ids)
        self.assertLessEqual(len(ids),3)

    def test_embedding_cache_and_token_counts(self):
        report={"models":{advisor.EMBED:"test"}}
        def embed(endpoint,payload):
            count=len(payload["input"])
            return dict(embeddings=[[1.,0.]]*count,prompt_eval_count=count)
        with patch.object(advisor,"api",side_effect=embed),patch.object(advisor,"await_unload"):
            for docs,n in [(["one","two"],3),(["one","two"],1),(["one","three"],2)]:
                references.vector_scores("query",docs,report)
                self.assertEqual(report["embedding_input_tokens"],n)
            report["models"][advisor.EMBED]="changed"
            references.vector_scores("query",["one","three"],report)
            self.assertEqual(report["embedding_input_tokens"],3)

    def run_ai(self,mode,ratings=None):
        p=ps.read_project("leather")
        p.stack=p.stack[:1]
        p.at=0
        p.mode=mode
        p.lock[1]=True
        def fake_chat(endpoint,request):
            self.assertEqual(endpoint,"chat")
            images=request["messages"][1]["images"]
            if len(images)>2:
                if ratings is None:
                    raise RuntimeError("Comparison unavailable")
                data={"scores":[dict(adherence=n,plausibility=n,detail=n) for n in ratings],
                      "observation":"The earlier render looks closer."}
            else:
                i=chat.call_count
                data={"tool":"apply_material","observation":f"Edit {i}",
                      "material":dict(p.surface.model_dump(),roughness=.1*i,color_gain=1.,metalness=1.)}
            return dict(message=dict(content=json.dumps(data)),prompt_eval_count=7,eval_count=2)
        def fake_render(run,p,mat,out):
            out.mkdir()
            preview=out/"preview.png"
            preview.write_bytes(b"test")
            return preview
        with patch.object(advisor,"ensure_models",return_value={}),patch.object(advisor,"await_unload"), \
             patch.object(references,"vector_scores",side_effect=lambda q,docs,r:[.8]*len(docs)), \
             patch.object(advisor,"api",side_effect=fake_chat) as chat,patch.object(advisor,"encode_image",return_value="img"), \
             patch.object(engine,"render",side_effect=fake_render),patch.object(engine,"bake"):
            path=engine.run_job("suggest",p,{},lambda _:None)
        info=load(path/"metrics.json")
        self.assertEqual(p.surface.metalness,0)
        self.assertEqual(p.surface.color_gain,.95)
        self.assertEqual(p.surface.model_dump(),info["material"])
        if "comparison_error" not in info:
            self.assertEqual(info["token_usage"]["total_tokens"],9*chat.call_count)
        return info

    def test_single_pass_variants(self):
        for mode,count in [("B1",0),("B2",3),("ALL",len(load(advisor.RULES)))]:
            info=self.run_ai(mode)
            self.assertEqual(len(info["retrieved"]),count)
            self.assertEqual(info["rag"],mode=="B2")
            self.assertEqual(len(info["turns"]),1)
            self.assertFalse(info.get("passes"))

    def test_final_vs_highest_scoring_render(self):
        last=self.run_ai("B3")
        self.assertEqual(last["selected_pass"],3)
        self.assertEqual(len(last["turns"]),3)
        best=self.run_ai("B4",[3,5,1])
        self.assertEqual(best["revisions"],2)
        self.assertEqual(best["selected_pass"],2)
        self.assertEqual(best["preview"],"pass-1/comparison.png")
        self.assertEqual(best["material"]["roughness"],.2)
        self.assertEqual(len(best["turns"]),4)
        self.assertEqual(best["turns"][-1]["images"],4)
        self.assertEqual(best["passes"][1]["points"],20)
        # Even the highest visual score cannot override a locked value or a hard request.
        best["passes"][1]["material"]["color_gain"]=1
        best["passes"][0]["material"]["metalness"]=1
        self.assertEqual(engine.best_pass(best["passes"],best)["pass"],3)

    def test_comparison_failure_preserves_a_valid_render(self):
        info=self.run_ai("B4")
        self.assertIn("unavailable",info["comparison_error"])
        self.assertEqual(info["selected_pass"],1)
        self.assertIsNone(info["token_usage"]["total_tokens"])

    def test_visual_scores_cannot_override_a_requested_finish(self):
        p=ps.read_project("leather")
        g=guidance.requirements(p,"Leather")
        passes=[]
        for i,(r,coat,score) in enumerate([(.77,.04,18),(.3,.45,14),(.66,.1,10)],1):
            mat=ps.Surface.values([r,0,1,.92,.2,coat,.2])
            passes.append({"pass":i,"material":mat.model_dump(),"points":score,
                           "checks":guidance.finish_checks(mat,g)})
        chosen=engine.best_pass(passes,{"guidance":g,"locked":{}})
        self.assertEqual(chosen["pass"],2)

    def test_usage(self):
        counts=token_usage(dict(rag=True,embedding_input_tokens=11,turns=[
            {"input_tokens":8,"output_tokens":5},{"input_tokens":9,"output_tokens":2}]))
        self.assertEqual(counts["total_tokens"],24)
        self.assertEqual(counts["embedding_input_tokens"],11)
        self.assertEqual(token_usage({})["total_tokens"],0)
        self.assertIsNone(token_usage({"turns":[{}]})["total_tokens"])

    def test_offline_project_export(self):
        before=self.p.source.read_bytes()
        job=engine.run_job("export",self.p,dict(size=1024,include=[False,False,True]),lambda _:None)
        self.assertEqual(before,self.p.source.read_bytes())
        self.assertTrue(load(job/"metrics.json")["valid_export"])
        self.assertTrue((job/"export/settings.json").exists())
        with self.assertRaises(ValueError):
            engine.job_path("nickel",job.name)

    def test_study_is_isolated(self):
        with patch.object(pipeline,"ensure_maps",return_value=self.p.raw),patch.object(pipeline,"export") as mock:
            path=pipeline.remaster(self.p.source,"matte finish","B0",self.root/"trial",42,lambda _:None)
        mock.assert_called_once()
        self.assertEqual(load(path/"project.json")["stack"][0]["v"][0],.75)
        self.assertFalse(ps.PROJECTS.exists())

    def test_study_summary_keeps_blind_review_separate(self):
        folder=self.root/"study"
        trial=folder/"runs"/"blind-id"/"job"
        (trial/"export").mkdir(parents=True)
        for path in [trial/"source.png",trial/"export"/"preview.png"]:
            Image.new("RGB",(64,64)).save(path)
        dump(folder/"plan.json",[dict(id="blind-id",method="B4",task=1,repetition=1,seed=42,request="Wet")])
        dump(trial/"metrics.json",dict(method="B4",workflow_version=2,status="complete",elapsed_s=10,
            valid_export=True,selected_pass=1,passes=[{},{}],examples=[{}],stages=[],turns=[],
            schema_failures=0,peak_device_mib=500,rag=True,embedding_input_tokens=24))
        result=benchmark.summarize(folder)["B4"]
        self.assertEqual(result["earlier_passes_selected"],1)
        self.assertEqual(result["with_retrieved_examples"],1)
        self.assertEqual(result["median_embedding_tokens_per_success"],24)
        self.assertNotIn("B4",(folder/"review"/"blank_ratings.csv").read_text(encoding="utf-8-sig"))
        self.assertTrue((folder/"review"/"blind-id"/"render.png").is_file())


if __name__=="__main__":
    unittest.main()
