import torch
from game import INPUTS, OUTPUTS
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.folded import binary_stages
from mcnn_neural.folded_training import FoldedNetwork
from train import GoNetwork, grow


def test_identity_growth_preserves_quantized_scores():
    shallow = FoldedNetwork(plan_stack((INPUTS, 56, OUTPUTS))).eval()
    graph, old_depth = grow(shallow.to_network("test_go5", {}), 2)
    assert old_depth == 1
    deeper = FoldedNetwork(plan_stack((INPUTS, 56, 56, OUTPUTS))).eval()
    deeper.initialize_from(graph)
    x = torch.cat((torch.zeros(1, INPUTS), torch.eye(INPUTS), torch.ones(1, INPUTS)))
    torch.testing.assert_close(shallow(x), deeper(x), rtol=0, atol=0)


def test_protected_channels_survive_the_exported_hidden_layers():
    model = GoNetwork(plan_stack((INPUTS, 56, 56, OUTPUTS)), carry=True)
    model.project_fixed_rows()
    layers = binary_stages(model.to_network("test_go5_carry", {}))
    for original in [[0] * INPUTS, [1] * INPUTS] + [
        [int(i == index) for i in range(INPUTS)] for index in range(INPUTS)
    ]:
        values = original
        for affine, activate in layers[:-1]:
            values = activate.evaluate(affine.evaluate(values))
            assert values[:INPUTS] == original


def test_policy_readouts_preserve_hidden_steps_and_skip_only_final_activation(tmp_path):
    from game import Policy
    from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal

    graph = Network(
        Signal(4), metadata={"quantization_scales": [[1] * 4, [1, 10, 1, 1]]}
    )
    graph.add(
        BinaryAffine(
            "hidden",
            tuple(tuple(int(i == j) for j in range(4)) for i in range(4)),
            (0,) * 4,
        )
    )
    graph.add(MonotonicActivation("step", ((0,),) * 4))
    graph.add(
        BinaryAffine(
            "head",
            ((6, 0, 0, 0), (50, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            (0, 0, -2, 0),
        )
    )
    graph.add(
        MonotonicActivation(
            "scores",
            (
                tuple(range(15)),
                tuple(range(0, 150, 10)),
                tuple(range(15)),
                tuple(range(15)),
            ),
        )
    )
    path = tmp_path / "policy.json"
    graph.save(path)
    assert Policy(path).predict([[1, 0, 0, 0]]).tolist() == [[6, 5, 0, 0]]
    assert Policy(path, readout="raw").predict([[1, 0, 0, 0]]).tolist() == [
        [6, 50, 0, 0]
    ]
    assert Policy(path, readout="normalized").predict([[1, 0, 0, 0]]).tolist() == [
        [6, 5, 0, 0]
    ]
