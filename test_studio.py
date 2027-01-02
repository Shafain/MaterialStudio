"""Run with python -m unittest -v. No model or Blender processes are required."""
import base64
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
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

    def steel_wall(self):
        p=ps.read_project("nickel")
        p.prompt="make it look like wall from the steel"
        p.stack[0].v=[.28,.51,1.2,1.35,.12,0,.2]
        p.metal="mask"
        return p

    def test_metal_names_are_context_not_values(self):
        p=self.steel_wall()
        for request,finish in [(p.prompt,"metal surface"),("a wall made from steel","metal surface"),
                               ("a wall of stainless steel","metal surface"),
                               ("make it look like a brushed steel wall","metal surface"),
                               ("a steel wall, no paint","metal surface"),
                               ("turn the concrete into steel","metal surface"),
                               ("clean bare steel","exposed metal"),
                               ("painted steel wall","covered metal"),("rusty steel","mixed metal"),
                               ("mixed steel panel with masked details","mixed metal"),
                               ("steel wall with chipped paint","mixed metal")]:
            with self.subTest(request=request):
                p.prompt=request
                g=guidance.requirements(p,"CHORD estimate")
                self.assertEqual(g["metal_request"],{"name":"steel","finish":finish})
                self.assertIn(finish,g["intents"])
                self.assertNotIn("metalness",g["bounds"])
                for value in [.33,.71,.93,1]:
                    self.assertEqual(guidance.enforce(p.surface.model_copy(update={"metalness":value}),g)[0].metalness,value)
        for request in ["make the steel wall look like concrete","make it look like steel blue fabric",
                        "make it less glossy","don't make it steel","lower the metalness of the steel"]:
            p.prompt=request
            self.assertNotIn("metal_request",guidance.requirements(p,"Steel"),request)

    def test_steel_target_respects_user_choices(self):
        p=self.steel_wall()
        self.assertNotIn("metal_request",guidance.requirements(p,"Steel",category_override="Stone"))
        p.lock[1]=True
        g=guidance.requirements(p,"Steel")
        self.assertTrue(g["warnings"])
        self.assertNotIn("metalness",g["bounds"])
        self.assertNotIn("metal_request",g)
        p.lock[1]=False
        for instruction,value in [("set metalness to 30%",.3),("keep the current metalness",.51),
                                  ("not metallic",0),("without a metallic finish",0),
                                  ("increase metalness by 10%",.561)]:
            p.prompt="A steel wall, "+instruction
            g=guidance.requirements(p,"Steel")
            self.assertEqual(guidance.enforce(p.surface,g)[0].metalness,value)
            self.assertNotIn("metal_request",g)

    def selection(self, *, notes=None, examples=None, **changes):
        data = dict(goal="Retain leather grain with a darker wet sheen.",category="Leather",
                    intents=["wet","darken"],metal_finish="none",metal_name="",
                    notes=["wet-film","base-color","leather-grain"] if notes is None else notes,
                    examples=examples or [])
        return dict(data, **changes)

    @staticmethod
    def model_response(data):
        return dict(message=dict(content=json.dumps(data)),prompt_eval_count=7,eval_count=2)

    def test_all_note_topics_reach_qwen_and_no_keyword_or_category_veto(self):
        p=self.steel_wall()
        p.prompt="Make this corridor look fit for a museum."
        # Deliberately put Qwen's choice below every other cosine match.
        notes=load(advisor.RULES)
        self.assertGreaterEqual(len(notes),100)
        self.assertEqual(len(set(n["id"] for n in notes)),len(notes))
        self.assertEqual(len(set(n["text"] for n in notes)),len(notes))
        scores=[-.8 if n["id"]=="polished-marble" else .9 for n in notes]
        first=self.selection(notes=["polished-marble"],goal="Polish the marble.",category="Stone",intents=["polish"])
        report={}
        with patch.object(references,"vector_scores",return_value=scores) as vectors, \
             patch.object(advisor,"api",side_effect=[self.model_response(first),
                 self.model_response(dict(notes=["polished-marble","detail"]))]) as api, \
             patch.object(guidance,"intents",side_effect=AssertionError("keyword fallback")), \
             patch.object(guidance,"category",side_effect=AssertionError("category fallback")):
            references.retrieve(p,report,dict(rules=notes,examples=[]))
        self.assertEqual(vectors.call_args.args[0],p.prompt)
        self.assertEqual(report["selection"]["catalog_size"],len(notes))
        self.assertEqual(report["guidance"]["category"],"Stone")
        self.assertEqual([r["id"] for r in report["retrieved"]],["polished-marble","detail"])
        self.assertEqual([r["rank"] for r in report["retrieved"]],[1,2])
        self.assertNotIn("score",report["retrieved"][0])
        self.assertEqual([t["phase"] for t in report["turns"]],["retrieve","select_notes"])
        self.assertEqual(token_usage(report)["total_tokens"],18)
        self.assertEqual(api.call_count,2)

    def test_bad_selection_retries_and_never_silently_uses_an_embedding_ranking(self):
        report={}
        invalid=self.model_response(self.selection(notes=["nonexistent"]))
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[1.]*len(d)), \
             patch.object(advisor,"api",return_value=invalid), self.assertRaises(ValueError):
            references.retrieve(self.p,report)
        self.assertEqual(report["retrieved"],[])
        self.assertEqual([t["attempt"] for t in report["turns"]],[1,2])

    def test_empty_selection_and_manual_control_priority(self):
        self.p.prompt="Give this the look of ash. Set roughness to 0.31."
        self.p.lock[1]=True
        report={"category_override":"Stone"}
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[1.]*len(d)), \
             patch.object(advisor,"api",side_effect=[self.model_response(self.selection(notes=[])),
                 self.model_response(dict(notes=[]))]):
            references.retrieve(self.p,report)
        self.assertEqual(report["retrieved"],[])
        self.assertEqual(report["guidance"]["category"],"Stone")
        self.assertEqual(report["guidance"]["bounds"]["roughness"]["min"],.31)
        self.assertNotIn("metalness",report["guidance"]["bounds"])

    def test_quoted_area_is_checked_against_request_and_only_on_flat_maps(self):
        p=self.steel_wall()
        p.prompt="Leave one fifth of the metal exposed."
        chosen=self.selection(goal=p.prompt,category="Metal",intents=[],metal_finish="mixed metal",
                              metal_name="steel",notes=["mixed-share"])
        report={"seed":83}
        responses=[chosen,dict(quote="one fifth",finish="mixed metal"),
                   dict(area_quote="one half",exposed_share=.5,notes=["mixed-share"]),
                   dict(area_quote="one fifth",exposed_share=.2,notes=["mixed-share"])]
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[0.]*len(d)), \
             patch.object(advisor,"api",side_effect=[self.model_response(x) for x in responses]):
            references.retrieve(p,report)
        target=report["guidance"]["metal_request"]
        self.assertEqual(target["area_target"],dict(quote="one fifth",exposed_share=.2))
        self.assertIn("validation_error",report["turns"][2])
        self.assertEqual(advisor.plan_seed(report),83)
        self.assertEqual(token_usage(report)["total_tokens"],36)
        wrong=engine.MetalReply(tool="apply_material",observation="Mixed.",coverage="mixed",material=p.surface)
        with self.assertRaises(engine.FinishConflict):
            engine.check_metal(wrong,target,True)
        engine.check_metal(wrong,target,False)
        engine.check_metal(wrong.model_copy(update={"material":p.surface.model_copy(update={"metalness":.2})}),target,True)

    def test_no_match_does_not_force_a_reference_or_invent_an_area(self):
        p=self.steel_wall()
        p.prompt="Show patches of exposed steel."
        reading=self.selection(goal=p.prompt,category="Metal",intents=[],metal_finish="mixed metal",
                               metal_name="steel",notes=[])
        report={}
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[1.]*len(d)), \
             patch.object(advisor,"api",side_effect=[self.model_response(reading),
                 self.model_response(dict(quote="patches",finish="mixed metal")),
                 self.model_response(dict(area_quote="",exposed_share=None,notes=[]))]):
            references.retrieve(p,report)
        self.assertEqual(report["retrieved"],[])
        self.assertNotIn("area_target",report["guidance"]["metal_request"])

    def test_model_labels_alone_cannot_adjust_brightness_or_relief(self):
        p=ps.read_project("leather")
        p.prompt="Soften the top coat."
        result=guidance.requirements(p,"",reading=self.selection(intents=["darken","less-detail"]))
        self.assertEqual(result["bounds"],{})
        self.assertEqual(guidance.enforce(p.surface,result),(p.surface,[]))

    def test_three_agent_cases_and_metrics(self):
        import check_intent
        cases=load(check_intent.CASES)
        self.assertEqual(len({case["id"] for case in cases}),32)
        keys={r["id"] for r in load(advisor.RULES)}
        for case in cases:
            _,report=check_intent.setup(case,{})
            self.assertNotIn("targets",report)
            self.assertTrue(set(case.get("allowed",[])+case.get("forbidden",[]))<=keys)
        self.assertEqual(check_intent.misses({"a":.31,"b":[.8,1],"c":.9},{"a":.31,"b":.8}),["c"])

    def test_metal_evidence_uses_the_source_and_custom_mask(self):
        p=self.steel_wall()
        stats=ps.metal_evidence(p)
        self.assertEqual(len(stats["roughness"]),3)
        self.assertEqual(stats["metalness"],sorted(stats["metalness"]))
        self.assertNotIn("editable_fraction",stats)
        p.save()
        Image.new("L",(64,64),128).save(self.root/"mask.png")
        ps.set_mask(p,self.root/"mask.png")
        self.assertAlmostEqual(ps.metal_evidence(p)["editable_fraction"],.502,places=3)

    def test_coverage_checks_distinguish_mixed_and_masked(self):
        p=self.steel_wall()
        def answer(coverage,value):
            return engine.MetalReply(tool="apply_material",observation="Texture evidence.",coverage=coverage,
                                    material=p.surface.model_copy(update={"metalness":value}))
        target=guidance.metal_request(p.prompt)
        engine.check_metal(answer("bare",1),target,True)
        engine.check_metal(answer("mixed",.48),target,True)
        engine.check_metal(answer("mixed",1),target,False)
        engine.check_metal(answer("covered",0),guidance.metal_request("painted steel wall"),True)
        with self.assertRaises(engine.FinishConflict):
            engine.check_metal(answer("mixed",1),target,True)
        with self.assertRaises(engine.FinishConflict):
            engine.check_metal(answer("covered",0),target,True)

    def test_verify_visible_surface_uses_request_and_checks_the_quote(self):
        p=self.steel_wall()
        p.prompt="Restore it as solid exposed bronze. Keep the panels dark."
        report=dict(locked={},guidance=dict(category="Metal",bounds={},intents=["detail","mixed metal"],
                    metal_request={"name":"bronze","finish":"mixed metal"}))
        replies=[dict(quote="painted bronze",finish="covered metal"),
                 dict(quote="solid exposed bronze",finish="exposed metal")]
        with patch.object(advisor,"api",side_effect=list(map(self.model_response,replies))) as api:
            references.verify_surface(p,report)
        self.assertEqual(report["guidance"]["metal_request"]["finish"],"exposed metal")
        self.assertEqual(report["guidance"]["intents"],["detail","exposed metal"])
        self.assertEqual(report["turns"][0]["images"],0)
        self.assertEqual(api.call_count,2)
        self.assertEqual(advisor.plan_seed(report),42)

    def test_metalness_override_suppresses_inferred_finish(self):
        p=self.steel_wall()
        with patch.object(advisor,"api") as api:
            for key in ("locked","manual_overrides","bounds"):
                g=dict(category="Metal",bounds={},metal_request={"name":"bronze","finish":"exposed metal"})
                report={"guidance":g}
                (g if key=="bounds" else report)[key]={"metalness":0}
                references.verify_surface(p,report)
                self.assertIsNone(engine.requested_surface(report))
            api.assert_not_called()

    def test_confirmed_metal_finish_is_shared_across_plan_and_review(self):
        p=self.steel_wall()
        g=dict(bounds={},category="Metal",intents=["exposed metal"],
               metal_request={"name":"bronze","finish":"exposed metal","evidence":"exposed bronze"})
        run=SimpleNamespace(report=dict(preset="CHORD estimate",initial=p.surface.model_dump(),
                            estimated={},locked={},guidance=g,passes=[{"baked_means":{"metalness":.91}}]))
        raw=dict(tool="apply_material",observation="Bare bronze with satin reflections.",
                 material=dict(p.surface.model_dump(),metalness=.91))
        with patch.object(advisor,"api",return_value=self.model_response(raw)) as api, \
             patch.object(advisor,"await_unload"),patch.object(advisor,"encode_image",return_value="img"):
            for preview in (None,p.source):
                result,note,_=engine.decision(run,p,p.surface,preview)
                self.assertEqual(result.metalness,.91)
                self.assertTrue(note.startswith("Bare bronze"))
                self.assertNotIn("coverage",api.call_args.args[1]["format"]["properties"])
                self.assertEqual(run.report["turns"][-1]["verified_coverage"],"bare")

    def test_metal_retry_accepts_model_choice_and_manual_review(self):
        for override in (None,.42):
            p=self.steel_wall()
            p.mode="B4"
            expected=.67 if override is None else override
            def fake_chat(endpoint,request):
                if request["format"]["title"]=="Selection":
                    return self.model_response(self.selection(notes=["unpainted-metal"],category="Metal",
                        goal="A steel wall.",intents=[],metal_name="steel",metal_finish="metal surface"))
                if request["format"]["title"]=="SurfaceIntent":
                    return self.model_response(dict(quote="",finish="unspecified"))
                if request["format"]["title"]=="NoteSelection":
                    return self.model_response(dict(notes=["unpainted-metal"]))
                initial=len(request["messages"][1]["images"])==1
                first=initial and len(request["messages"])==2
                prompt=json.loads(request["messages"][1]["content"].splitlines()[0])
                if initial:
                    self.assertNotIn("metalness",prompt["required_ranges"])
                    self.assertIn("source_map_p10_p50_p90",prompt)
                    self.assertIn("shader_notes",prompt)
                elif override is not None:
                    self.assertEqual(prompt["confirmed_controls"]["metalness"],override)
                value=0 if first or (not initial and override is not None) else .67
                prediction=dict(p.surface.model_dump(),metalness=value,roughness=.37)
                reply=dict(tool="apply_material",material=prediction,
                           observation="Assumed paint." if first else "Visible deposits break up the surface.")
                if initial or override is None:
                    reply["coverage"]="covered" if first else "mixed"
                return dict(message=dict(content=json.dumps(reply)),prompt_eval_count=5,eval_count=2)
            def confirm(plan):
                self.assertEqual(plan["proposed"]["metalness"],.67)
                self.assertEqual(plan["coverage"],"mixed")
                self.assertIn("Visible deposits",plan["observation"])
                return dict(action="apply",material=dict(plan["proposed"],metalness=expected))
            with patch.object(advisor,"ensure_models",return_value={}),patch.object(advisor,"await_unload"), \
                 patch.object(references,"vector_scores",side_effect=lambda q,d,r:[.8]*len(d)), \
                 patch.object(advisor,"encode_image",return_value="img"),patch.object(engine,"raw_means",return_value=(.37,0)), \
                 patch.object(advisor,"api",side_effect=fake_chat),patch.object(engine,"bake"), \
                 patch.object(engine,"render",return_value=self.root/"preview.png"):
                path=engine.run_job("suggest",p,{},lambda _:None,confirm)
            info=load(path/"metrics.json")
            self.assertEqual([t["phase"] for t in info["turns"]],
                             ["retrieve","verify_surface","select_notes","plan","plan","review"])
            self.assertNotIn("review_error",info)
            self.assertEqual(info["turns"][3]["rejected"]["material"]["metalness"],0)
            self.assertIn("finish_conflict",info["turns"][3])
            self.assertEqual(info["schema_failures"],0)
            self.assertEqual(info["token_usage"]["total_tokens"],48)
            self.assertEqual(info["turns"][4]["applied"]["metalness"],.67)
            self.assertEqual(info["turns"][5]["applied"]["metalness"],expected)
            self.assertEqual(p.surface.metalness,expected)
            self.assertNotIn("Assumed paint",info["observation"])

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
             patch.object(advisor,"api",side_effect=[self.model_response(self.selection(examples=["E1"])),
                 self.model_response(dict(notes=["wet-film"])),self.model_response(self.selection()),
                 self.model_response(dict(notes=["wet-film"])),self.model_response(self.selection(examples=["E1"])),
                 self.model_response(dict(notes=["wet-film"]))]), \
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
                 patch.object(advisor,"api",side_effect=[self.model_response(self.selection(intents=[],goal=p.prompt)),
                     self.model_response(dict(notes=["wet-film"]))]), \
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
        def fake_run(file,request,method,*,out,seed,snapshot,progress,legacy_b0=False):
            self.assertFalse(legacy_b0)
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
        self.assertEqual(g["metal_request"]["name"],"metal")
        self.assertNotIn("metalness",g["bounds"])
        self.assertEqual(adjusted.metalness,p.surface.metalness)
        p.lock[1]=True
        g=guidance.requirements(p,"Leather")
        self.assertTrue(g["warnings"])
        self.assertEqual(guidance.enforce(p.surface,g)[0].metalness,0)
        p.prompt="Use roughness 1.8"
        with self.assertRaises(ValueError):
            guidance.requirements(p,"Leather")

    def test_examples_selected_by_model_only_after_approval(self):
        p=ps.read_project("leather")
        good=self.save_example(p,"Wet leather, dark satin","Leather")
        avoid=self.save_example(p,"Dry leather","Leather")
        different=self.save_example(p,"Wet concrete","Stone")
        references.set_enabled(avoid.id,False)
        report={}
        def choose(project,log,catalog,samples):
            self.assertEqual({v[1] for v in samples.values()},{good.caption,different.caption})
            key=next(k for k,v in samples.items() if v[1]==different.caption)
            return SimpleNamespace(model_dump=lambda:self.selection(),examples=[key],notes=["wet-film"])
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[-.5]*len(d)), \
             patch.object(references,"choose",side_effect=choose), \
             patch.object(references,"read_notes",return_value=["wet-film"]):
            references.retrieve(p,report)
        self.assertEqual([r["id"] for r in report["examples"]],[different.id])
        self.assertNotIn("score",report["examples"][0])

    def test_existing_finish_is_not_a_request_for_more_gloss(self):
        p=ps.read_project("leather")
        p.prompt="The leather is too shiny. Make it matte."
        answer=self.selection(goal="Soften the leather sheen.",notes=["matte"],intents=["matte"])
        report={}
        with patch.object(references,"vector_scores",side_effect=lambda q,d,r:[.52]*len(d)), \
             patch.object(advisor,"api",side_effect=[self.model_response(answer),
                 self.model_response(dict(notes=["matte"]))]):
            references.retrieve(p,report)
        self.assertEqual(report["guidance"]["intents"],["matte"])
        self.assertEqual([row["id"] for row in report["retrieved"]],["matte"])
        self.assertEqual(guidance.intents("This is too dull, polish it."),["polish"])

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

    def run_ai(self,mode,ratings=None,preferences=()):
        p=ps.read_project("leather")
        p.prompt+=" Set brightness to 0.95."
        p.stack=p.stack[:1]
        p.at=0
        p.mode=mode
        p.lock[1]=True
        votes = iter(preferences)
        def fake_chat(endpoint,request):
            self.assertEqual(endpoint,"chat")
            images=request["messages"][1].get("images",[])
            if request["format"]["title"]=="Selection":
                return self.model_response(self.selection())
            if request["format"]["title"]=="NoteSelection":
                return self.model_response(dict(notes=["wet-film","base-color","leather-grain"]))
            if "choice" in request["format"]["properties"]:
                data={"choice":next(votes),"evidence":"The grain is clearer."}
            elif len(images)>2:
                if ratings is None:
                    raise RuntimeError("Comparison unavailable")
                rendered=json.loads(request["messages"][1]["content"].splitlines()[0])["renders"]
                in_order=[ratings[round(row["controls"]["roughness"]*10)-1] for row in rendered.values()]
                data={"scores":[dict(candidate=label,metalness_percent=0,evidence="Highlight and relief.",adherence=n,
                                     plausibility=n,detail=n) for label,n in zip("ABC",in_order)],
                      "observation":"The earlier render looks closer."}
            else:
                i=chat.call_count-(2 if mode in ("B2","B3","B4") else 0)
                data={"tool":"apply_material","observation":f"Edit {i}",
                      "material":dict(p.surface.model_dump(),roughness=.1*i,color_gain=1.,metalness=1.)}
            return dict(message=dict(content=json.dumps(data)),prompt_eval_count=7,eval_count=2)
        def fake_render(run,p,mat,out):
            out.mkdir()
            preview=out/"preview.png"
            Image.new("L",(80,80),round(255*mat.roughness)).save(preview)
            (out/"comparison.png").write_bytes(b"pair")
            return preview
        with patch.object(advisor,"ensure_models",return_value={}),patch.object(advisor,"await_unload"), \
             patch.object(references,"vector_scores",side_effect=lambda q,docs,r:[.8]*len(docs)), \
             patch.object(advisor,"api",side_effect=fake_chat) as chat,patch.object(advisor,"encode_image",side_effect=lambda path,size:str(path)), \
             patch.object(engine,"render",side_effect=fake_render),patch.object(engine,"bake"):
            def confirm(plan):
                self.assertEqual(plan["workflow"],mode+" · "+workflows.CHOICES[mode][0])
                return dict(action="apply", material=plan["proposed"])
            path=engine.run_job("suggest",p,{},lambda _:None,confirm)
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
            self.assertEqual(info["method"],mode)
            self.assertEqual(len(info["retrieved"]),count)
            self.assertEqual(info["rag"],mode=="B2")
            self.assertEqual(len(info["turns"]),3 if mode=="B2" else 1)
            self.assertFalse(info.get("passes"))
            self.assertEqual(info.get("preview"),"pass-0/comparison.png")
            self.assertEqual([s["name"] for s in info["stages"]].count("cycles_preview"),1)
            self.assertEqual(info["feedback_limit"],0)

    def test_consecutive_workflows_all_start_at_the_same_chord_surface(self):
        p=self.p
        p.prompt="Give the stone a softer sheen."
        p.stack[0].v=[.25,1,1.1,1.2,.12,.35,.2]
        p.stack[0].job="previous-edit"
        original=p.stack[0].model_copy(deep=True)
        start=ps.chord_surface(.47,.0015).model_dump()
        edited=dict(start,roughness=.25,metalness=1.,normal_strength=1.1,color_gain=1.2,height=.12,coat_weight=.35)
        def references_for(scene,report,data):
            self.assertEqual(scene.surface.model_dump(),start)
            self.assertEqual(scene.stack[scene.at].p,-1)
            report["guidance"]=guidance.requirements(scene,report["preset"])
        def model(endpoint,payload):
            message=payload["messages"][1]
            fields=json.loads(message["content"].splitlines()[0])
            first=len(message["images"])==1
            self.assertEqual(fields["preset"],"CHORD estimate")
            self.assertEqual(fields["starting"],start)
            self.assertEqual(fields["current"],start if first else edited)
            self.assertEqual(fields["CHORD_means"],dict(roughness=.47,metalness=.0015))
            return self.model_response(dict(tool="apply_material" if first else "accept_preview",
                                            material=edited,observation="Test material."))
        def confirm(plan):
            self.assertEqual(plan["initial"],start)
            self.assertEqual(plan["proposed"],edited)
            return dict(action="apply",material=plan["proposed"])
        def draw(run,scene,mat,out):
            out.mkdir()
            (out/"comparison.png").write_bytes(b"test")
            return out/"preview.png"
        with patch.object(engine,"raw_means",return_value=(.47,.0015)),patch.object(engine,"bake"), \
             patch.object(engine,"render",side_effect=draw),patch.object(advisor,"encode_image",return_value="test"), \
             patch.object(advisor,"ensure_models",return_value={}),patch.object(advisor,"await_unload"), \
             patch.object(references,"retrieve",side_effect=references_for),patch.object(advisor,"api",side_effect=model):
            for mode in ("B4","B0","B1","B2","B3","ALL","B1"):
                with self.subTest(mode=mode):
                    p.mode=mode
                    prior=p.at
                    job=engine.run_job("suggest",p,{},lambda _:None,confirm)
                    info=load(job/"metrics.json")
                    self.assertEqual(info["initial"],start)
                    self.assertEqual(info["origin_job"],"")
                    self.assertEqual(info["start_source"],"chord")
                    self.assertEqual(info["material"],start if mode=="B0" else edited)
                    self.assertEqual(p.at,prior+(mode!="B0"))
                    self.assertEqual(p.stack[0],original)
                    self.assertEqual(p.surface.model_dump(),edited)
                    self.assertEqual(engine.recent(p.id)[0]["initial"],start)
        self.assertEqual(ps.read_project(p.id).stack,p.stack)

    def test_chord_start_preserves_explicit_locks_and_relative_requests_on_replan(self):
        p=self.p
        p.mode="B1"
        p.prompt="Increase roughness by 10% and keep the current brightness."
        p.stack[0].v=[.25,.9,1.1,1.2,.12,.35,.2]
        p.lock[1]=True
        start=ps.chord_surface(.47,.0015).model_dump()
        response=self.model_response(dict(tool="apply_material",material=start,observation="Plan."))
        def confirm(plan):
            self.assertEqual(plan["initial"],start)
            self.assertEqual(plan["locked"],{"metalness":.9})
            self.assertEqual(plan["proposed"],dict(start,roughness=.517,metalness=.9))
            return dict(action="apply",material=plan["proposed"])
        def replan(plan):
            confirm(plan)
            if plan["guidance"]["category"]!="Fabric":
                return dict(action="replan",category="Fabric")
            return dict(action="cancel")
        before=p.model_dump()
        with patch.object(engine,"raw_means",return_value=(.47,.0015)),patch.object(engine,"render_once"), \
             patch.object(advisor,"encode_image",return_value="test"),patch.object(advisor,"ensure_models",return_value={}), \
             patch.object(advisor,"api",return_value=response),patch.object(advisor,"await_unload"):
            job=engine.run_job("suggest",p,{},lambda _:None,replan)
            info=load(job/"metrics.json")
            self.assertEqual(info["status"],"cancelled")
            self.assertEqual(len(info["turns"]),2)
            self.assertEqual(p.model_dump(),before)
            self.assertEqual(ps.read_project(p.id).model_dump(),before)
            engine.run_job("suggest",p,{},lambda _:None,confirm)
            self.assertEqual(p.surface.model_dump(),dict(start,roughness=.517,metalness=.9))

    def test_chord_only_uses_original_maps_and_ignores_prompt_and_locks(self):
        p=self.p
        p.mode="B0"
        p.rough="uniform"
        p.metal="custom"  # No custom mask is required for the baseline.
        p.lock=[True]*7
        expected=ps.chord_surface(*ps.raw_means(p.raw))
        def check(run,scene,mat,out):
            self.assertEqual((scene.rough,scene.metal),("detail","mask"))
            self.assertEqual(mat,expected)
            for key in ps.CHANNELS:
                with Image.open(p.raw/(key+".png")) as src, Image.open(out/"maps"/(key+".png")) as result:
                    resized=src.convert(result.mode).resize(result.size,Image.Resampling.LANCZOS)
                    np.testing.assert_array_equal(np.asarray(result),np.asarray(resized))
            with Image.open(out/"maps/height.png") as height:
                self.assertEqual(height.getextrema(),(0,0))
            for name in ("preview.png","comparison.png"):
                (out/name).write_bytes(b"preview")
        with patch.object(engine,"render",side_effect=check) as render, \
             patch.object(advisor,"ensure_models",side_effect=AssertionError), \
             patch.object(advisor,"api",side_effect=AssertionError), \
             patch.object(references,"retrieve",side_effect=AssertionError), \
             patch.object(engine,"decision",side_effect=AssertionError):
            for prompt in ("","Apply a wet varnish and force all metalness to 1"):
                p.prompt=prompt
                state=p.model_dump()
                job=engine.run_job("suggest",p,{},lambda _:None,lambda _:self.fail("Unexpected Qwen plan"))
                info=load(job/"metrics.json")
                self.assertEqual(p.model_dump(),state)
                self.assertEqual(info["material"],expected.model_dump())
                self.assertEqual(info["request"],"")
                self.assertFalse(info["turns"])
                self.assertFalse(info["rag"])
                self.assertEqual(info["token_usage"]["qwen_calls"],0)
                self.assertEqual(info["token_usage"]["embedding_input_tokens"],0)
                self.assertEqual(info["token_usage"]["total_tokens"],0)
                self.assertEqual(info["preview"],"pass-0/comparison.png")
            self.assertEqual(render.call_count,2)
        self.assertEqual(engine.recent(p.id)[0]["label"],"B0 · CHORD only")

    def test_recover_old_single_pass_images_without_inference(self):
        p=self.p
        with patch.object(engine,"decision",side_effect=AssertionError), \
             patch.object(advisor,"ensure_models",side_effect=AssertionError):
            for mode in ("B1","B2"):
                info=self.run_ai_record(p,mode)
                job=engine.JOBS/mode
                job.mkdir(parents=True)
                dump(job/"metrics.json",info)
                def draw(run,scene,material,out):
                    for name in ("preview.png","comparison.png"):
                        (out/name).write_bytes(b"image")
                with patch.object(engine,"render",side_effect=draw):
                    picture=engine.render_saved_preview(p,job.name,lambda _:None)
                row=next(r for r in engine.recent(p.id) if r["id"]==mode)
                self.assertEqual(row["comparison_image"],picture.as_uri())
                self.assertEqual(load(job/"metrics.json"),info)

    @staticmethod
    def run_ai_record(p,mode):
        return dict(method=mode,workflow_version=7,action="suggest",status="complete",project_id=p.id,
                    input_sha256=ps.sha256(p.source),angle=p.angle,shape=ps.SHAPES[p.shape],
                    roughness_mode=p.rough,metalness_mode=p.metal,material=p.surface.model_dump())

    def test_all_notes_renders_approved_values_once_and_skips_cancel(self):
        p=self.p
        p.mode="ALL"
        p.lock[1]=True
        def confirm(plan):
            self.assertTrue(plan["render_once"])
            self.assertFalse(plan["visual"])
            return dict(action="apply", material=dict(plan["proposed"],roughness=.37,metalness=1))
        def render(run,project,material,out):
            self.assertEqual((material.roughness,material.metalness),(.37,0))
            self.assertTrue((out/"maps/basecolor.png").is_file())
            for name in ("preview.png","comparison.png"):
                (out/name).write_bytes(b"test")
        with patch.object(advisor,"ensure_models",return_value={}), \
             patch.object(engine,"decision",return_value=(p.surface,"Plan","apply_material")) as decide, \
             patch.object(engine,"render",side_effect=render) as draw:
            job=engine.run_job("suggest",p,{},lambda _:None,confirm)
            self.assertEqual(decide.call_count,1)
            info=load(job/"metrics.json")
            self.assertEqual(info["revisions"],0)
            self.assertEqual(info["stages"][-1]["name"],"cycles_preview")
            entry=engine.recent(p.id)[0]
            folder=engine.JOBS/job.name/"pass-0"
            self.assertEqual(entry["comparison_image"],(folder/"comparison.png").as_uri())
            self.assertEqual(entry["material_image"],(folder/"preview.png").as_uri())
            cancelled=engine.run_job("suggest",p,{},lambda _:None,lambda plan:None)
            self.assertEqual(load(cancelled/"metrics.json")["status"],"cancelled")
            self.assertEqual(draw.call_count,1)

    def test_all_notes_retry_preserves_measurements_and_scene(self):
        p=self.p
        p.mode="ALL"
        p.angle=-35
        p.shape=1
        original=p.surface
        with patch.object(advisor,"ensure_models",return_value={}), \
             patch.object(engine,"decision",return_value=(original,"Plan","apply_material")), \
             patch.object(engine,"render",side_effect=RuntimeError("Blender unavailable")):
            job=engine.run_job("suggest",p,{},lambda _:None)
        self.assertEqual(engine.recent(p.id)[0]["preview_error"],"Blender unavailable")
        self.assertEqual(p.stack[p.at].job,job.name)
        files=[job/"metrics.json",job/"tokens.csv",ps.DATA/"tokens.csv"]
        before=[f.read_bytes() for f in files]
        p.shape=2
        p.angle=45
        p.rough="uniform"
        p.stack[p.at].v[0]=.99
        state=p.model_dump()
        def render(run,scene,material,out):
            self.assertEqual((scene.shape,scene.angle,scene.rough),(1,-35,"detail"))
            self.assertEqual(material,original)
            (out/"comparison.png").write_bytes(b"pair")
        with patch.object(engine,"render",side_effect=render) as draw,patch.object(engine,"decision") as decide:
            path=engine.render_saved_preview(p,job.name,lambda _:None)
            self.assertEqual(engine.render_saved_preview(p,job.name),path)
            self.assertEqual(draw.call_count,1)
            decide.assert_not_called()
        self.assertEqual(state,p.model_dump())
        self.assertEqual(before,[f.read_bytes() for f in files])
        entry=engine.recent(p.id)[0]
        self.assertNotIn("preview_error",entry)
        self.assertEqual(entry["comparison_image"],path.as_uri())
        self.assertEqual(entry["time"],(job/"metrics.json").stat().st_mtime)

    def test_final_vs_highest_scoring_render(self):
        last=self.run_ai("B3")
        self.assertEqual(last["selected_pass"],3)
        self.assertEqual(len(last["turns"]),5)
        best=self.run_ai("B4",[3,5,1])
        self.assertEqual(best["revisions"],2)
        self.assertEqual(best["selected_pass"],2)
        self.assertEqual(best["preview"],"pass-1/comparison.png")
        self.assertEqual(best["material"]["roughness"],.2)
        self.assertEqual(len(best["turns"]),7)
        self.assertEqual([t["render_order"] for t in best["turns"][-2:]],[[1,2,3],[2,3,1]])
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

    def test_tied_winner_is_applied_and_reaches_lab(self):
        info = self.run_ai("B4",[5,5,3],["B","A"])
        self.assertEqual(info["selected_pass"],2)
        self.assertEqual(info["material"]["roughness"],.2)
        self.assertEqual(info["preview"],"pass-1/comparison.png")
        self.assertEqual(info["token_usage"]["qwen_calls"],9)
        self.assertEqual(ps.read_project("leather").surface.roughness,.2)
        history = engine.recent("leather")[0]
        self.assertEqual(history["workflow_version"],workflows.VERSION)
        self.assertEqual(history["tie_break"]["result"],"confirmed")
        self.assertEqual([v["pass"] for v in history["tie_break"]["votes"]],[2,2])

    def test_visual_score_beats_a_soft_finish_check(self):
        p=ps.read_project("leather")
        g=guidance.requirements(p,"Leather")
        passes=[]
        for i,(r,coat,score) in enumerate([(.77,.04,18),(.3,.45,14),(.66,.1,10)],1):
            mat=ps.Surface.values([r,0,1,.92,.2,coat,.2])
            passes.append({"pass":i,"material":mat.model_dump(),"points":score,
                           "checks":guidance.finish_checks(mat,g)})
        chosen=engine.best_pass(passes,{"guidance":g,"locked":{}})
        self.assertLess(sum(chosen["checks"].values()),sum(passes[1]["checks"].values()))
        self.assertEqual(chosen["pass"],1)

    def test_map_conflict_only_for_grounded_opposite_endpoints(self):
        exposed={"finish":"exposed metal","evidence":"solid exposed metal"}
        covered={"finish":"covered metal","evidence":"hide under opaque paint"}
        self.assertTrue(engine.surface_conflict(exposed,.00151,"mask"))
        self.assertTrue(engine.surface_conflict(covered,1,"uniform"))
        self.assertIsNone(engine.surface_conflict(exposed,.00151,"custom"))
        self.assertIsNone(engine.surface_conflict(exposed,.55,"mask"))
        self.assertIsNone(engine.surface_conflict({"finish":"exposed metal"},0,"uniform"))
        self.assertIsNone(engine.surface_conflict({"finish":"mixed metal","evidence":"chips"},1,"mask"))

    def test_compare_checks_candidate_identity_and_reconsiders_reversed_adherence(self):
        run,passes=self.tie_case()
        run.report["initial"]=self.p.surface.model_dump()
        run.report["guidance"]["metal_request"]={"name":"bronze","finish":"exposed metal","evidence":"bare bronze"}
        self.p.prompt="Restore bare bronze"
        self.p.metal="mask"
        passes[0]["material"]["roughness"]=.1
        passes[0]["review"]="No metallic response."
        for i,item in enumerate(passes):
            folder=(run.path/item["render"]).parent/"maps"
            folder.mkdir(parents=True)
            for prop,val in (("metalness",255*i),("roughness",120)):
                Image.new("L",(10,10),val).save(folder/(prop+".png"))
        def score(letter,n):
            return dict(candidate=letter,metalness_percent=100 if letter=="B" else 0,
                        evidence="Visible reflection",adherence=n,plausibility=4,detail=4)
        def result(rows):
            return self.model_response(dict(scores=rows,observation="Compare the reflections."))
        replies=[result([score("A",5),score("B",1)]),result([score("B",5),score("A",1)]),
                 result([dict(score("B",4),candidate="A"),dict(score("A",2),candidate="B")])]
        with patch.object(advisor,"api",side_effect=replies) as api,patch.object(advisor,"await_unload"), \
             patch.object(advisor,"encode_image",side_effect=lambda path,size:str(path)):
            engine.compare(run,self.p,passes)
        user=api.call_args_list[0].args[1]["messages"][1]
        facts=json.loads(user["content"].splitlines()[0])
        self.assertEqual(facts["image_order"],["A","B","SOURCE"])
        self.assertEqual(user["images"][-1],str(self.p.source))
        self.assertEqual(facts["renders"]["A"]["prior_feedback"],passes[0]["review"])
        self.assertEqual(facts["renders"]["A"]["baked_means"]["metalness"],0)
        self.assertEqual([item["points"] for item in passes],[11,17])
        self.assertEqual([j["candidate"] for j in passes[1]["judgments"]],["B","A"])
        self.assertEqual(passes[1]["scores"]["adherence"],4.5)
        self.assertEqual(api.call_args_list[0].args[1]["options"]["seed"],api.call_args_list[-1].args[1]["options"]["seed"])
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],2)
        self.assertEqual(passes[0]["unmet"],["metalness"])
        self.assertEqual(token_usage(run.report)["total_tokens"],27)

    def test_comparison_retries_if_a_candidate_gets_the_wrong_map_value(self):
        run,passes=self.tie_case()
        run.report["initial"]=self.p.surface.model_dump()
        passes[0]["material"]["roughness"]=.1
        passes[1]["baked_means"]={"metalness":.996,"roughness":.47}
        def response(percent):
            scores=[dict(candidate=k,metalness_percent=v,evidence="Visible highlights.",
                         adherence=4,plausibility=4,detail=4) for k,v in [("A",0),("B",percent)]]
            return self.model_response(dict(scores=scores,observation="Similar details."))
        with patch.object(advisor,"api",side_effect=[response(0),response(100),TimeoutError("offline")]), \
             patch.object(advisor,"await_unload"),patch.object(advisor,"encode_image",return_value="preview"):
            engine.compare(run,self.p,passes)
        self.assertIn("Candidate B",run.report["turns"][0]["validation_error"])
        self.assertEqual(run.report["turns"][1]["attempt"],2)
        self.assertIn("Only the first",run.report["comparison_warning"])
        self.assertEqual(passes[1]["points"],16)

    def test_comparison_rejects_duplicate_candidate_ids(self):
        run,passes=self.tie_case()
        run.report["initial"]=self.p.surface.model_dump()
        reply=dict(candidate="A",metalness_percent=0,evidence="Fine grain.",adherence=4,plausibility=4,detail=4)
        invalid=self.model_response(dict(scores=[reply,reply],observation="Indistinguishable."))
        with patch.object(advisor,"api",return_value=invalid),patch.object(advisor,"await_unload"), \
             patch.object(advisor,"encode_image",return_value="preview"):
            with self.assertRaisesRegex(ValueError,"two invalid"):
                engine.compare(run,self.p,passes)
        self.assertNotIn("scores",passes[0])

    def test_bronze_door_prefers_the_highest_eligible_visual_score(self):
        run,passes=self.tie_case(3,["polish","detail"])
        for item,rough,gain,score in zip(passes,[.52,.47,.35],[1.18,1,1.2],[14,20,8],strict=True):
            material=ps.Surface.values([rough,1,1.1,gain,.12,0,.2])
            item.update(material=material.model_dump(),points=score,
                        checks=guidance.finish_checks(material,run.report["guidance"]))
        self.assertEqual([sum(x["checks"].values()) for x in passes],[1,1,2])
        chosen,reason=engine.select_render(run,self.p,passes)
        self.assertEqual(chosen["pass"],2)
        self.assertIn("20/20",reason)
        self.assertNotIn("tie_break",run.report)
        # A required range disqualifies the highest score, then a lock disqualifies the next.
        run.report["guidance"]["bounds"]["color_gain"]=dict(min=1.1,max=1.3,reason="Required")
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],1)
        run.report["locked"]={"roughness":.35}
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],3)

    def test_archived_b4_recommendation_preserves_history_and_never_guesses_a_tie(self):
        run,passes=self.tie_case(2)
        passes[1].update(points=10,checks={"sharp highlights":True})
        saved=dict(run.report,project_id="marble",method="B4",workflow_version=5,
                   passes=passes,selected_pass=2,status="complete")
        path=engine.JOBS/"archived"/"metrics.json"
        path.parent.mkdir(parents=True)
        dump(path,saved)
        history=engine.recent("marble")[0]
        self.assertEqual(history["selected_pass"],2)
        self.assertEqual(history["current_recommendation"],1)
        self.assertEqual(history["passes"],passes)
        self.assertEqual(load(path),saved)
        self.assertIsNone(engine.current_recommendation(dict(saved,workflow_version=6)))
        self.assertIsNone(engine.current_recommendation(dict(saved,locked={"roughness":passes[1]["material"]["roughness"]})))
        passes[1].update(points=19,checks={})
        self.assertIsNone(engine.current_recommendation(saved))

    def test_prompt_comparison_precedes_finish_checks_in_visual_ties(self):
        run,passes=self.tie_case(3)
        passes[0]["checks"]={"surface detail":False,"sharp highlights":False}
        passes[1]["checks"]={"surface detail":True,"sharp highlights":False}
        passes[2]["checks"]={"surface detail":True,"sharp highlights":True}
        passes[2]["points"]=18
        # The first render has fewer checks, but wins both direct comparisons.
        chosen,requests=self.judge_tie(run,passes,["B","A"])
        self.assertEqual(chosen,1)
        self.assertEqual(run.report["tie_break"]["candidates"],[1,2])
        self.assertEqual(len(requests),2)
        run.report["workflow_version"]=8
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],2)

    def test_unscored_fallback_uses_finish_checks_and_earliest_pass(self):
        run,passes=self.tie_case(3)
        for item in passes:
            item.pop("points")
            item["checks"]={"surface detail":item["pass"]>1}
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],2)
        run.report["locked"]={"roughness":.3}
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],1)

    def tie_case(self, count=2, tags=()):
        report = dict(turns=[], seed=71, locked={}, guidance=dict(intents=list(tags), bounds={}))
        run = SimpleNamespace(report=report, path=self.root, stage=lambda *args: nullcontext())
        self.p.prompt = "Compare the finish"
        passes = [{"pass":i+1, "checks":{}, "points":19, "render":f"pass-{i}/preview.png",
                   "material":dict(self.p.surface.model_dump(), roughness=.3-i*.06)}
                  for i in range(count)]
        return run, passes

    def judge_tie(self, run, passes, replies):
        for item in passes:
            path=run.path/item["render"]
            if not path.is_file():
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new("L",(80,80),item["pass"]*60).save(path)
        answers = iter(replies)
        def vote(endpoint, payload):
            reply = next(answers)
            if isinstance(reply, Exception):
                raise reply
            return dict(message=dict(content=json.dumps(dict(choice=reply,evidence="Visible highlight."))),
                        prompt_eval_count=9,eval_count=3)
        with patch.object(advisor,"api",side_effect=vote) as api, patch.object(advisor,"await_unload"), \
             patch.object(advisor,"encode_image",side_effect=lambda path,size:str(path)):
            chosen,_ = engine.select_render(run,self.p,passes)
        return chosen["pass"], [c.args[1] for c in api.call_args_list]

    def test_tied_renders_require_agreement_after_rotation(self):
        run,passes = self.tie_case()
        winner,requests = self.judge_tie(run,passes,["A","B"])
        self.assertEqual(winner,2)
        self.assertEqual(run.report["tie_break"]["result"],"confirmed")
        self.assertEqual(token_usage(run.report)["total_tokens"],24)
        self.assertEqual(requests[0]["options"]["seed"],requests[1]["options"]["seed"])
        self.assertNotIn("C",requests[0]["format"]["properties"]["choice"]["enum"])
        for request,levels in zip(requests,[(120,60),(60,120)],strict=True):
            user=request["messages"][1]
            self.assertEqual(json.loads(user["content"]),dict(request=self.p.prompt,left_to_right=["A","B"]))
            self.assertEqual(len(user["images"]),1)
            with Image.open(io.BytesIO(base64.b64decode(user["images"][0]))) as sheet:
                self.assertEqual([sheet.getpixel((x,90))[0] for x in [40,120]],list(levels))
        run,passes = self.tie_case()
        self.assertEqual(self.judge_tie(run,passes,["A","A"])[0],1)
        self.assertEqual(run.report["tie_break"]["result"],"disagreement")

    def test_three_way_tie_moves_every_image(self):
        run,passes = self.tie_case(3)
        winner,requests = self.judge_tie(run,passes,["B","A"])
        self.assertEqual(winner,2)
        self.assertEqual(run.report["tie_break"]["result"],"confirmed")
        orders = [v["order"] for v in run.report["tie_break"]["votes"]]
        self.assertTrue(all(a!=b for a,b in zip(*orders)))
        self.assertEqual([len(r["messages"][1]["images"]) for r in requests],[1,1])
        self.assertEqual(json.loads(requests[0]["messages"][1]["content"])["left_to_right"],["A","B","C"])

    def test_baked_measurements_follow_each_render_in_both_orders(self):
        run,passes=self.tie_case(tags=["detail","polish"])
        for item,rough in zip(passes,[.47,.15],strict=True):
            item["material"]["roughness"]=rough
            item["baked_means"]=dict(roughness=rough,metalness=.982)
        winner,requests=self.judge_tie(run,passes,["A","B"])
        self.assertEqual(winner,2)
        for request,order in zip(requests,[[2,1],[1,2]],strict=True):
            user=json.loads(request["messages"][1]["content"])
            self.assertEqual(user["rendered_map_means"],{
                letter:passes[i-1]["baked_means"] for letter,i in zip("AB",order,strict=True)})
        self.assertEqual([t["render_order"] for t in run.report["turns"]],[[2,1],[1,2]])

    def test_tie_cannot_restore_a_disqualified_candidate(self):
        run,passes = self.tie_case(3)
        run.report["guidance"]["bounds"]["roughness"] = dict(min=.2,max=.4,reason="test")
        passes[2]["points"] = 20
        self.assertEqual(self.judge_tie(run,passes,["A","B"])[0],2)
        self.assertEqual(run.report["tie_break"]["candidates"],[1,2])
        run.report["locked"] = {"roughness":.3}
        self.assertEqual(engine.best_pass(passes,run.report)["pass"],1)

    def test_tie_fallback_and_version_three(self):
        for replies,kind in [(["tie"],"inconclusive"),(["A",RuntimeError("offline")],"unavailable")]:
            run,passes = self.tie_case(3)
            passes[0]["points"] = 12
            self.assertEqual(self.judge_tie(run,passes,replies)[0],2)
            self.assertEqual(run.report["tie_break"]["result"],kind)
            self.assertEqual("comparison_error" in run.report, kind=="unavailable")
        run,passes = self.tie_case()
        run.report["workflow_version"] = 3
        self.assertEqual(self.judge_tie(run,passes,[]),(1,[]))

    def test_roughness_does_not_decide_for_the_judge(self):
        run,passes = self.tie_case(tags=["polish"])
        for i,value in enumerate([76,61]):
            folder = self.root/f"pass-{i}"/"maps"
            folder.mkdir(parents=True)
            Image.new("L",(64,64),value).save(folder/"roughness.png")
        self.assertEqual(self.judge_tie(run,passes,["B","A"])[0],1)
        self.assertEqual(run.report["tie_break"]["result"],"confirmed")
        run.report["guidance"]["intents"] = ["matte"]
        self.assertEqual(self.judge_tie(run,passes,["A","B"])[0],2)
        self.assertEqual(run.report["tie_break"]["result"],"confirmed")
        passes[1]["material"]["metalness"] = .84
        self.assertEqual(self.judge_tie(run,passes,["tie"])[0],1)
        self.assertEqual(run.report["tie_break"]["result"],"inconclusive")

    def test_detail_similarity_cannot_override_the_requested_change(self):
        run,passes = self.tie_case(tags=["detail","polish"])
        rng = np.random.default_rng(17)
        def texture():
            return Image.fromarray(rng.integers(0,180,(128,128),dtype=np.uint8))
        before = texture()
        for i,im in enumerate([texture(),before]):
            folder = self.root/f"pass-{i}"
            (folder/"maps").mkdir(parents=True)
            Image.new("L",(128,128),70).save(folder/"maps"/"roughness.png")
            im.save(folder/"preview.png")
        before.save(self.root/"pass-0"/"before.png")
        self.assertEqual(self.judge_tie(run,passes,["B","A"])[0],1)
        self.assertEqual(run.report["tie_break"]["result"],"confirmed")
        Image.new("L",(128,128),127).save(self.root/"pass-0"/"before.png")
        self.assertEqual(self.judge_tie(run,passes,["tie"])[0],1)
        self.assertEqual(run.report["tie_break"]["result"],"inconclusive")

    def test_split_votes_use_adherence_and_identical_images_do_not_invent_a_vote(self):
        run,passes=self.tie_case()
        passes[0]["scores"]={"adherence":3}
        passes[1]["scores"]={"adherence":4}
        self.assertEqual(self.judge_tie(run,passes,["A","A"])[0],2)
        self.assertEqual(run.report["tie_break"]["fallback"],"adherence")
        for item in passes:
            Image.new("L",(80,80),118).save(run.path/item["render"])
        self.assertEqual(self.judge_tie(run,passes,[]),(2,[]))
        self.assertEqual(run.report["tie_break"]["result"],"identical")

    def test_door_tie_adds_a_midpoint_and_scores_all_three_together(self):
        run,_=self.tie_case(tags=["detail","polish"])
        self.p.mode="B4"
        run.report.update(revisions=0,initial=self.p.surface.model_dump())
        start=ps.Surface.values([.47,.98,1.1,1.2,.12,.35,.2])
        gloss=start.model_copy(update={"roughness":.15})
        def model(endpoint,payload):
            renders=json.loads(payload["messages"][1]["content"].splitlines()[0])["renders"]
            rows=[]
            for letter,entry in renders.items():
                n=5 if entry["controls"]["roughness"]==.31 else 3
                rows.append(dict(candidate=letter,metalness_percent=98,evidence="Reflections on panels.",
                                 adherence=n,plausibility=4,detail=4))
            return self.model_response(dict(scores=rows,observation="Compared the panels."))
        with patch.object(engine,"decision",side_effect=[(gloss,"gloss","apply_material"),
                 (gloss,"enough","accept_preview")]),patch.object(engine,"bake"), \
             patch.object(engine,"render") as renderer,patch.object(advisor,"api",side_effect=model), \
             patch.object(advisor,"await_unload"),patch.object(advisor,"encode_image",return_value="test"):
            mat,_=engine.review(run,self.p,start,"initial")
        self.assertEqual(renderer.call_count,3)
        self.assertEqual(mat,start.model_copy(update={"roughness":.31}))
        self.assertEqual(run.report["selected_pass"],3)
        self.assertEqual(run.report["preview"],"pass-2/comparison.png")
        self.assertEqual(run.report["revisions"],2)
        self.assertEqual(run.report["roughness_trial"]["points"],14)
        self.assertEqual(run.report["roughness_trial"]["status"],"scored")
        self.assertEqual([item["points"] for item in run.report["passes"]],[14,14,18])
        self.assertEqual([t["phase"] for t in run.report["turns"]],
                         ["compare","compare_rotated","compare_midpoint","compare_midpoint_rotated"])
        self.assertEqual(token_usage(run.report)["qwen_calls"],4)

    def test_midpoint_requires_a_controlled_eligible_tie_and_a_spare_render(self):
        with patch.object(engine,"render_candidate") as renderer:
            for case in ["full","single","clear","multiple","locked","manual","close","partial","unscored"]:
                run,passes=self.tie_case({"full":3,"single":1}.get(case,2))
                if case=="clear": passes[1]["points"]=18
                if case=="multiple": passes[1]["material"]["metalness"]=.5
                if case=="locked": run.report["locked"]={"roughness":.3}
                if case=="manual": run.report["guidance"]["bounds"]["roughness"]=dict(min=.3,max=.3,reason="Edit")
                if case=="close": passes[1]["material"]["roughness"]=.3001
                if case=="partial": run.report["comparison_warning"]="Only one order"
                if case=="unscored": passes[1].pop("points")
                engine.try_midpoint(run,self.p,passes)
                self.assertNotIn("roughness_trial",run.report,case)
            renderer.assert_not_called()

    def test_failed_midpoint_preserves_the_original_tie(self):
        for kind in ("render_failed","scoring_failed"):
            run,passes=self.tie_case()
            run.report["comparison_note"]="first comparison"
            with patch.object(engine,"bake"),patch.object(engine,"render",
                    side_effect=RuntimeError("Blender") if kind=="render_failed" else None), \
                 patch.object(engine,"compare",side_effect=TimeoutError("offline")):
                engine.try_midpoint(run,self.p,passes)
            self.assertEqual(run.report["roughness_trial"]["status"],kind)
            self.assertEqual(run.report["comparison_note"],"first comparison")
            self.assertEqual([x["points"] for x in engine.finalists(passes,run.report)],[19,19])
            self.assertEqual(self.judge_tie(run,passes,["A","B"])[0],2)

    def test_usage(self):
        counts=token_usage(dict(rag=True,embedding_input_tokens=11,turns=[
            {"input_tokens":8,"output_tokens":5},{"input_tokens":9,"output_tokens":2}]))
        self.assertEqual(counts["total_tokens"],24)
        self.assertEqual(counts["embedding_input_tokens"],11)
        self.assertEqual(token_usage({})["total_tokens"],0)
        self.assertIsNone(token_usage({"turns":[{}]})["total_tokens"])

    def test_clip_meter_excludes_padding_and_forwards_tokenizer_result(self):
        from extract import ClipTokenMeter
        class Tokenizer:
            model_max_length=7
            result={"attention_mask":np.array([[1,1,1,0,0,0,0],[1,1,1,1,0,0,0]])}
            def __call__(self,labels,**kwargs):
                return self.result
        meter=ClipTokenMeter(Tokenizer())
        self.assertEqual(meter.model_max_length,7)
        self.assertIs(meter(["Normal","Basecolor"],padding="max_length"),Tokenizer.result)
        self.assertEqual(meter.prompts,[{"label":"Normal","tokens":3,"slots":7},
                                        {"label":"Basecolor","tokens":4,"slots":7}])

    def test_chord_tokens_and_cache_are_separate_from_llm_usage(self):
        from runtime import token_label
        prompts=[{"label":"Other","tokens":8,"slots":77}]
        report=dict(cached=False,chord={"clip_prompts":prompts},stages=[dict(name="chord",status="ok")],
                    turns=[dict(input_tokens=7,output_tokens=4)],rag=True,embedding_input_tokens=17)
        measured=token_usage(report)
        self.assertEqual(measured["chord_input_tokens"],8)
        self.assertEqual(measured["chord_token_source"],"measured")
        self.assertEqual((measured["total_tokens"],measured["embedding_input_tokens"]),(11,17))
        self.assertIn("CHORD CLIP   8 (measured)",token_label(report))
        self.assertEqual(token_usage(dict(report,cached=True,stages=[]))["chord_input_tokens"],0)
        self.assertIsNone(token_usage(dict(report,stages=[dict(name="chord",status="failed")]))["chord_input_tokens"])
        self.assertIsNone(token_usage(dict(report,chord={"clip_prompts":None}))["chord_input_tokens"])

    def test_chord_historical_counts_and_project_report(self):
        from usage import write_report
        profile=load(self.p.raw/"chord.json")
        log=dict(method="extract",project_id=self.p.id,input_file="sample.png",status="complete",
                 chord=profile,cached=False,stages=[dict(name="chord",status="ok")])
        self.assertEqual(token_usage(log)["chord_token_source"],"reconstructed")
        other=dict(profile,sd_config_revision="unknown")
        self.assertIsNone(token_usage(dict(log,chord=other))["chord_input_tokens"])
        for key in ("first","second","third"):
            folder=engine.JOBS/key
            folder.mkdir(parents=True)
            dump(folder/"metrics.json",log if key=="first" else dict(log,cached=True,stages=[]))
        runs=engine.recent(self.p.id)
        self.assertEqual(len(runs),3)
        self.assertEqual(sum(r["token_usage"]["chord_input_tokens"] for r in runs),13)
        self.assertEqual([x["tokens"] for x in runs[0]["chord_prompts"]],[4,3,6])
        report=write_report(engine.JOBS)
        self.assertEqual(report.name,"tokens.csv")
        self.assertTrue(report.read_bytes().startswith(b"\xef\xbb\xbf"))
        project,=self.csv_rows(report)
        self.assertEqual(project["runs"],"3")
        self.assertEqual(project["chord_clip_input_tokens"],"13")
        self.assertEqual(project["chord_token_source"],"reconstructed")
        details=self.csv_rows(report.with_name("token_runs.csv"))
        self.assertEqual(sum(r["chord_token_source"]=="cached" for r in details),2)
        self.assertEqual(self.csv_rows(report.with_name("token_calls.csv")),[])
        self.assertEqual(benchmark.chord_summary([r["token_usage"] for r in runs]),
                         dict(median_chord_tokens_per_success=0,reconstructed_chord_counts=1,successes_with_chord_counts=3))

    @staticmethod
    def csv_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_csv_usage_groups_jobs_and_keeps_call_detail(self):
        from usage import write_report, save_all_runs
        name='A long, "quoted" filename · 素材.png'
        info=dict(method="B4",project_id="abc",project="Walnut",input_file=name,
                  status="complete",cached=True,rag=True,embedding_input_tokens=17,
                  workflow_version=4,turns=[
                      dict(phase="plan",input_tokens=1200,output_tokens=5),
                      dict(phase="tie_break",attempt=2,input_tokens=11,output_tokens=2)])
        for key,changes in [("a",{}),("b",dict(status="cancelled")),("c",dict(status="running")),
                            ("d",dict(project_id="def",status="failed",project="=1+2",turns=[{}]))]:
            folder=engine.JOBS/key
            folder.mkdir(parents=True)
            dump(folder/"metrics.json",dict(info,**changes))
        bad=engine.JOBS/"bad"
        bad.mkdir()
        (bad/"metrics.json").write_text("not json",encoding="utf-8")
        path=write_report(engine.JOBS)
        first,second=self.csv_rows(path)
        self.assertEqual(first["input_file"],name)
        self.assertEqual((first["project_id"],first["runs"],first["qwen_calls"]),("abc","2","4"))
        self.assertEqual((first["qwen_input_tokens"],first["qwen_output_tokens"],
                          first["qwen_total_tokens"]),("2422","14","2436"))
        self.assertEqual((first["nomic_input_tokens"],first["chord_clip_input_tokens"]),("34","0"))
        self.assertEqual(second["project_name"],"'=1+2")
        self.assertEqual(second["qwen_total_tokens"],"")
        runs=self.csv_rows(path.with_name("token_runs.csv"))
        self.assertEqual({r["run_id"]:r["status"] for r in runs},
                         {"a":"complete","b":"cancelled","d":"failed","bad":"unreadable"})
        calls=self.csv_rows(path.with_name("token_calls.csv"))
        self.assertEqual(len(calls),5)
        self.assertEqual((calls[1]["phase"],calls[1]["attempt"],calls[1]["qwen_total_tokens"]),
                         ("tie_break","2","13"))
        self.assertEqual(calls[-1]["qwen_total_tokens"],"")
        saved=self.root/"all projects.csv"
        self.assertEqual(save_all_runs(saved,engine.JOBS),4)
        self.assertEqual(self.csv_rows(saved),runs)
        self.assertTrue(runs[0]["recorded_at"])

    def test_download_matches_individual_run_usage_without_touching_summary(self):
        from usage import save_all_runs
        summary=engine.JOBS.parent/"tokens.csv"
        summary.write_bytes(b"existing summary")
        destination=self.root/"my report.csv"
        destination.write_bytes(b"previous report")
        with self.assertRaisesRegex(ValueError,"No saved runs"):
            save_all_runs(destination,engine.JOBS)
        self.assertEqual(destination.read_bytes(),b"previous report")
        for name,method,count in [("first","B1",200),("second","B4",440)]:
            folder=engine.JOBS/name
            folder.mkdir(parents=True)
            dump(folder/"metrics.json",dict(project_id=self.p.id,project=self.p.name,method=method,
                 status="complete",cached=True,rag=method=="B4",embedding_input_tokens=18,
                 turns=[dict(phase="plan",input_tokens=count,output_tokens=16)]))
        self.assertEqual(save_all_runs(destination,engine.JOBS),2)
        self.assertEqual(summary.read_bytes(),b"existing summary")
        data=self.csv_rows(destination)
        self.assertEqual([row["qwen_total_tokens"] for row in data],["216","456"])
        current={r["id"]:r["token_usage"] for r in engine.recent(self.p.id)}
        for row in data:
            usage=current[row["run_id"]]
            self.assertEqual(int(row["qwen_total_tokens"]),usage["total_tokens"])
            self.assertEqual(int(row["nomic_input_tokens"]),usage["embedding_input_tokens"])
            self.assertEqual(int(row["chord_clip_input_tokens"]),usage["chord_input_tokens"])

    def test_csv_automatic_run_and_locked_summary(self):
        info=self.run_ai("B2")
        path=next(engine.JOBS.glob("*/tokens.csv"))
        single,=self.csv_rows(path)
        self.assertEqual(int(single["qwen_total_tokens"]),info["token_usage"]["total_tokens"])
        self.assertEqual([single],self.csv_rows(engine.JOBS.parent/"token_runs.csv"))
        self.assertFalse(path.with_suffix(".txt").exists())
        with patch.object(engine,"write_report",side_effect=PermissionError("open file")):
            self.assertEqual(self.run_ai("B1")["status"],"complete")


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
        self.assertEqual(load(path/"project.json")["stack"][0]["v"],ps.chord_surface(*ps.raw_means(self.p.raw)).array())
        self.assertEqual(workflows.label(load(path/"metrics.json")),"B0 · CHORD only")
        self.assertEqual(workflows.label({"method":"B0","workflow_version":7}),"B0 · Scripted preset")
        self.assertFalse(ps.PROJECTS.exists())

    def test_study_and_editor_share_the_chord_start(self):
        expected=ps.chord_surface(*ps.raw_means(self.p.raw))
        with patch.object(pipeline,"ensure_maps",return_value=self.p.raw),patch.object(pipeline,"export"), \
             patch.object(advisor,"ensure_models",return_value={}), \
             patch.object(engine,"decision",return_value=(expected,"test","apply_material")) as plan:
            path=pipeline.remaster(self.p.source,"Soften it","B1",self.root/"trial",42,lambda _:None)
        self.assertEqual(plan.call_args.args[2],expected)
        self.assertEqual(load(path/"metrics.json")["initial"],expected.model_dump())
        self.assertEqual(load(path/"project.json")["stack"][0]["v"],expected.array())

    def test_frozen_old_b0_still_uses_its_original_protocol(self):
        with patch.object(pipeline,"ensure_maps",return_value=self.p.raw),patch.object(pipeline,"export"):
            path=pipeline.remaster(self.p.source,"matte finish","B0",self.root/"old",42,lambda _:None,legacy_b0=True)
        self.assertEqual(load(path/"project.json")["stack"][0]["v"][0],.75)
        self.assertEqual(workflows.label(load(path/"metrics.json")),"B0 · Scripted preset")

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
