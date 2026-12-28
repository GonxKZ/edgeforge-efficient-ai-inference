"""The floating-point file that every other ONNX variant is compared with.

It can be declared BF16: OpenVINO takes the same file and computes in that type.
"""

import time

from edgeforge import provenance
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.compression import Recipe, RecipeRequest
from edgeforge.contracts.family import FamilyInfo
from edgeforge.contracts.precision import DType, Precision
from edgeforge.export.onnx import export, prepared, share_weights, write_reference
from edgeforge.store.files import record


class OnnxFloat:
    format = "onnx"

    def refuses(self, family: FamilyInfo, precision: Precision) -> str | None:
        wanted = (Precision(), Precision(compute=DType.BF16))
        return None if precision in wanted else "this recipe only writes FP32, to compute in FP32 or in BF16"

    def build(self, request: RecipeRequest) -> Artifact:
        if request.parameters or request.exceptions or request.calibration:
            raise ValueError("this recipe has nothing to choose: no parameters, no exceptions and no calibration")
        started = time.time()
        request.workdir.mkdir(parents=True, exist_ok=True)
        module = prepared(request.family, request.checkpoint)
        sources = request.family.network().graphs(module)
        done = {s.name: export(s, request.workdir) for s in sources}
        reference = write_reference(request.family, sources[0], request.workdir)
        models = share_weights(request.workdir, [e.file for e in done.values()])
        return Artifact(
            variant=request.variant,
            family=request.family.info.name,
            format=self.format,
            identity=request.checkpoint.identity,
            root=request.workdir,
            model_files=models,
            files=tuple(record(request.workdir, f) for f in (*models, reference)),
            graphs={name: e.graph for name, e in done.items()},
            declared=request.precision,
            layers=done["main"].layers,
            quantized=(),
            skipped={},
            portable=True,
            provenance=provenance.stamp(started=started, parents=(request.checkpoint.sha256,)),
        )


def create() -> Recipe:
    return OnnxFloat()
