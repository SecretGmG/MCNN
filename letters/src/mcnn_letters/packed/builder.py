"""Convert compiled dense training models into the shared typed network format."""

from mcnn_neural.builder import (
    BinaryAffine,
    EncodeBits,
    MonotonicActivation,
    Network,
    Signal,
)


def network_from_packed(model, classes=None):
    if model.config.conv or model.config.pool_after:
        raise ValueError(
            "builder adapter currently supports dense classifiers; convolution/pool export is not implemented"
        )
    if classes is not None and len(classes) != model.config.classes:
        raise ValueError("output class labels do not match the model")
    graph = Network(
        Signal(model.config.image[0] * model.config.image[1]),
        name=model.config.name,
        metadata={
            "image": list(model.config.image),
            "classes": list(classes)
            if classes is not None
            else [str(i) for i in range(model.config.classes)],
        },
    )
    for index, stage in enumerate(model.stages):
        weights, bias, offset, lanes = stage.binary_engine(lanes_override=1)
        if lanes != 1 or len(weights) != len(stage.weight):
            raise ValueError("unsupported positive-padding layer")
        graph.add(
            BinaryAffine(
                f"layer{index}.affine",
                tuple(map(tuple, weights.tolist())),
                tuple(bias.tolist()),
            )
        )
        graph.add(
            MonotonicActivation(
                f"layer{index}.activation",
                tuple(map(tuple, (stage.thresholds + offset[:, None]).tolist())),
            )
        )
        if index < len(model.stages) - 1:
            next_stage = model.stages[index + 1]
            bits = next_stage.layout["input_bits"]
            if bits != 1 or next_stage.layout.get("dual_rails", True):
                graph.add(
                    EncodeBits(
                        f"layer{index}.bits",
                        bits,
                        next_stage.layout.get("dual_rails", True),
                    )
                )
    return graph
