import logging
from itertools import product

import pytest
import sympy as sym

from wigner import PHI, THETA, Su2Group
from wigner.utils import trigsimp

Su2Group._cache_dir = None

logger = logging.getLogger(__name__)

DIMS = [2, 3, 4, 5]
FAMILY = [0, 1, -1]


@pytest.mark.parametrize("dim", DIMS)
def test_gell_mann(dim: int):
    group = Su2Group(dim)
    logger.debug("%s", group)

    assert group.dim == dim
    assert 2 * group.j + 1 == dim

    su2_basis = group.gell_mann_basis
    assert len(su2_basis) == dim**2 - 1

    for i, j in product(range(dim**2 - 1), repeat=2):
        su2_i = su2_basis[i]
        su2_j = su2_basis[j]

        if i != j:
            assert sym.trace(su2_i @ su2_j).is_zero
        else:
            assert sym.trace(su2_i @ su2_j).is_positive


@pytest.mark.parametrize("dim", DIMS)
def test_group_j(dim: int):
    group = Su2Group(dim)

    assert group.jx.is_hermitian
    assert group.jx.shape == (dim, dim)

    assert group.jy.is_hermitian
    assert group.jy.shape == (dim, dim)

    assert group.jz.is_hermitian
    assert group.jz.shape == (dim, dim)

    J2 = group.jx**2 + group.jy**2 + group.jz**2
    assert J2 == group.j * (group.j + 1) * sym.eye(dim, dim)


def simp(expr: sym.Expr) -> sym.Expr:
    return sym.simplify(sym.expand_complex(expr))


@pytest.mark.parametrize("dim, s", list(product(DIMS, FAMILY)))
def test_wigner_reality(dim: int, s: int):
    group = Su2Group(dim, s)

    logger.debug("%s", group.parity)

    assert sym.Eq(group.parity.H, group.parity) == sym.true
    assert sym.Eq(group.kernel.H, group.kernel) == sym.true

    assert sym.Eq(group.parity, group.kernel.subs(THETA, 0).subs(PHI, 0)) == sym.true


@pytest.mark.parametrize("dim, s", list(product(DIMS, FAMILY)))
def test_wigner_standarization(dim: int, s: int):
    group = Su2Group(dim, s)

    assert (
        sym.Eq(
            sym.simplify(
                sym.integrate(
                    group.kernel * group.dmu,
                    (THETA, 0, sym.pi),
                    (PHI, 0, 2 * sym.pi),
                )
            ),
            sym.eye(dim),
        )
        == sym.true
    )


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_upper_bound_0(dim: int):
    group = Su2Group(dim, 0)

    assert (
        sym.Eq(group.wigner_transform_upper_bound, sym.simplify(sym.sqrt(dim)))
        == sym.true
    )


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_upper_bound_m1(dim: int):
    group = Su2Group(dim, -1)

    expected = sym.zeros(dim, dim)
    expected[0, 0] = 1
    assert sym.Eq(group.parity, expected) == sym.true

    logger.info("%s", group.wigner_transform_upper_bound)


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_upper_bound_p1(dim: int):
    group = Su2Group(dim, +1)

    expected = sym.zeros(dim, dim)
    for i in range(dim):
        expected[i, i] = (-1) ** i * sym.binomial(dim, i + 1)
    assert sym.Eq(group.parity, expected) == sym.true

    logger.info("%s", group.wigner_transform_upper_bound)


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_displacement(dim: int):
    group = Su2Group(dim)

    assert simp(group.disp.H @ group.disp) == sym.eye(dim)
    assert group.disp.shape == (dim, dim)

    assert not group.disp.free_symbols.difference([THETA, PHI])

    disp = group.disp
    disp_theta = disp.diff(THETA)
    disp_phi = disp.diff(PHI)

    assert sym.Eq(simp(disp_theta + sym.I * disp @ group.jy), sym.zeros(dim))
    assert sym.Eq(simp(disp_phi + sym.I * group.jz @ disp), sym.zeros(dim))

    logger.debug("%s", disp)


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_kernel(dim: int):
    group = Su2Group(dim)

    assert sym.trace(group.parity) == 1
    assert sym.trace(group.kernel) == 1

    assert sym.simplify(sym.expand(sym.trace(group.parity**2))) == dim
    assert sym.simplify(sym.expand(sym.trace(group.kernel**2))) == dim


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_pure_state(dim: int):
    group = Su2Group(dim)

    for i in range(dim):
        psi = sym.Matrix.zeros(dim, 1)
        psi[i] = 1

        wg_i = group._wigner_pure(psi)
        assert sym.im(wg_i).is_zero

        for j in range(i):
            psi = sym.Matrix.zeros(dim, 1)
            psi[i] = psi[j] = 1 / sym.sqrt(2)

            wg_ij = group._wigner_pure(psi)
            assert sym.im(wg_ij).is_zero


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_operator(dim: int):
    group = Su2Group(dim)

    for gm in group.gell_mann_basis:
        wg0 = group._wigner_op(gm)
        assert sym.im(wg0).is_zero

        wg1 = trigsimp(
            sum(
                ein_val * sum(group._wigner_pure(ein_vec) for ein_vec in ein_vecs)
                for ein_val, _, ein_vecs in gm.eigenvects()
                if not ein_val.is_zero
            )
        )
        assert sym.Eq(wg0, wg1) == sym.true


@pytest.mark.parametrize("dim", DIMS)
def test_wigner_basis(dim: int):
    group = Su2Group(dim)

    assert len(group.wigner_basis) == len(group.gell_mann_basis)

    for wg in group.wigner_basis + [group.wigner_transform_expr]:
        logger.debug("%s", wg)

        for angle in [THETA, PHI]:
            for k in range(1, dim):
                assert wg.count(sym.cos(k * angle) ** 2) == 0
                assert wg.count(sym.sin(k * angle) ** 2) == 0

                for l in range(1, dim):
                    assert wg.count(sym.cos(k * angle) * sym.sin(l * angle)) == 0
