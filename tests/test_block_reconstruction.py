import pytest
import torch

from sparsify.pruning import block_reconstruction


def test_block_fit_matches_exact_masked_solve_and_keeps_fixed_weights():
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(5, 7, generator=generator, dtype=torch.float64)
    samples = torch.randn(2, 20, 4, generator=generator, dtype=weights.dtype)
    samples[1, :, 3] = 0
    gram = samples.mT @ samples
    victims = torch.tensor([
        [1, 0, 0, 1, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.bool)
    survivors = torch.tensor([
        [0, 1, 0, 0, 1, 0, 1],
        [1, 0, 1, 1, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 0, 1, 1, 0],
    ], dtype=torch.bool)
    weights[1, 5] = 0.0  # an already halted weight
    original = weights.clone()
    damping = 0.03
    expected = weights.clone()
    expected[victims] = 0
    for block, columns in enumerate((slice(0, 4), slice(4, 7))):
        width = columns.stop - columns.start
        matrix = gram[block, :width, :width]
        matrix = matrix + damping * matrix.diagonal().mean() * torch.eye(width, dtype=matrix.dtype)
        for row in range(len(weights)):
            removed = victims[row, columns].nonzero().flatten()
            free = survivors[row, columns].nonzero().flatten()
            rhs = matrix[free][:, removed] @ weights[row, columns][removed]
            expected[row, columns][free] += torch.linalg.solve(matrix[free][:, free], rhs)

    observed = block_reconstruction.fit_block_survivors(
        weights, victims, survivors, gram, damping=damping, row_chunk=2,
    )

    torch.testing.assert_close(observed, expected, rtol=1e-10, atol=1e-11)
    assert torch.equal(weights, original)
    assert torch.equal(observed[~(victims | survivors)], original[~(victims | survivors)])


def test_block_fit_damps_rank_deficient_and_dead_activations():
    # The first block has duplicate inputs and one dead input. The second is entirely dead.
    gram = torch.tensor([[[1., 1., 1., 0.], [1., 1., 1., 0.], [1., 1., 1., 0.], [0., 0., 0., 0.]],
                         [[0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.]]])
    weights = torch.tensor([[2., 3., -4., 5., -6., 7., 8., 9.]])
    victims = torch.tensor([[True, False, False, False, True, False, False, False]])
    survivors = ~victims
    observed = block_reconstruction.fit_block_survivors(
        weights, victims, survivors, gram, damping=1e-4,
    )

    correction = 2.0 / (2.0 + 0.75e-4)
    expected = torch.tensor([[0., 3. + correction, -4. + correction, 5., 0., 7., 8., 9.]])
    torch.testing.assert_close(observed, expected)


def test_block_fit_rejects_overlapping_victims_and_survivors():
    weights = torch.ones(1, 2)
    mask = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match="disjoint"):
        block_reconstruction.fit_block_survivors(weights, mask, mask, torch.eye(2)[None])
