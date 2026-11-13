import zipfile

import torch

from experiment import ROOT, render, trajectories
from mcnn_letters.checkpointing import atomic_json_save
from mcnn_letters.data import _idx
from mcnn_letters.packed import load_model, preprocess
from mcnn_letters.workflow import measure

torch.set_num_threads(1)
model, _ = load_model("letters/models/digits10/model.pt")
with zipfile.ZipFile(ROOT / "data/pendigits.zip") as archive:
    examples = trajectories(archive, "tes")
labels = torch.tensor([label for _, label, _ in examples])
source = ROOT / "data"
images = _idx((source / "t10k-images-idx3-ubyte.gz").read_bytes(), 3)[:, None]
mnist = {"images": preprocess(images.float() / 255, (10, 10), 105 / 255, "pixel_area"),
         "labels": _idx((source / "t10k-labels-idx1-ubyte.gz").read_bytes(), 1).long()}
report = {"mnist_test": measure(model, mnist)}
for name,variant in [("pen_test","thin"),("pen_test_thick","thick")]:
    report[name] = measure(model, {"images":render(examples,10,variant),"labels":labels})
atomic_json_save(report, ROOT / "existing-digits10-reference.json")
print(report)
