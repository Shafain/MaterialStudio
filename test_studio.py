"""Run with python -m unittest -v. No model calls, Blender, or training are needed."""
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
import training
from runtime import load, token_usage


class StudioTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for module,key,subdir in [(ps,"DATA",""),(ps,"PROJECTS","projects"),(ps,"CACHE","cache"),
                                   (engine,"JOBS","runs"),(training,"EXAMPLES","examples"),
                                   (training,"ADAPTERS","training")]:
            stub=patch.object(module,key,self.root/subdir)
            stub.start()
            self.addCleanup(stub.stop)
        self.p=ps.read_project("marble")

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

    def test_texture_identity_and_validation_split(self):
        training.approve(self.p,"Satin stone")
        training.approve(self.p,"Satin stone")
        self.assertEqual(len(training.records()),1)
        training.approve(self.p,"Polished")
        self.assertFalse(training.status()["ready"])
        training.approve(ps.read_project("leather"),"Matt leather")
        split=training.split(training.records())
        self.assertFalse({r['texture'] for r in split['train']} & {r['texture'] for r in split['validation']})
        self.assertTrue(split['train'] and split['validation'])
        self.assertEqual(training.status()["adapters"],[])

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


if __name__=="__main__":
    unittest.main()
