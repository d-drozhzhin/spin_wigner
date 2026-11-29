import atexit
import logging
import pickle
from collections.abc import Callable
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Concatenate, Optional, Union

import numpy as np
import sympy as sym
import sympy.physics.quantum.cg as cg
import sympy.physics.quantum.spin as spin

from wigner.utils import trigsimp

logger = logging.getLogger(__name__)


def _gell_mann_dict(a: int, b: int) -> dict[tuple[int, int], sym.Expr]:
    gell_mann_dict: dict[tuple[int, int], sym.Expr] = {}

    if a == b:
        for n in range(a):
            gell_mann_dict[n, n] = 1
        gell_mann_dict[a, a] = -a
    else:
        if a < b:
            _ab = 1
        else:
            _ab = sym.I

        gell_mann_dict[a, b] = _ab
        gell_mann_dict[b, a] = sym.conjugate(_ab)

    return gell_mann_dict


def _gell_mann_x(d: int) -> list[sym.ImmutableSparseMatrix]:
    return [
        sym.ImmutableSparseMatrix(d, d, _gell_mann_dict(a, b))
        for b in range(d)
        for a in range(b)
    ]


def _gell_mann_y(d: int) -> list[sym.ImmutableSparseMatrix]:
    return [
        sym.ImmutableSparseMatrix(d, d, _gell_mann_dict(a, b))
        for a in range(d)
        for b in range(a)
    ]


def _gell_mann_z(d: int) -> list[sym.ImmutableSparseMatrix]:
    return [sym.ImmutableSparseMatrix(d, d, _gell_mann_dict(a, a)) for a in range(1, d)]


def _gell_mann_basis(d: int) -> list[sym.ImmutableSparseMatrix]:
    return _gell_mann_z(d) + _gell_mann_x(d) + _gell_mann_y(d)


THETA, PHI = sym.symbols("theta, phi", real=True)


class Su2Group:
    _cache_dir: Optional[Path] = Path(__file__).parent / ".cache"
    _cache: Optional[dict[tuple[int, sym.Expr], Su2Group]] = None
    _cached_attrs: list[str] = [
        "_rx",
        "_ry",
        "_rz",
        "_disp",
        "_parity",
        "_kernel",
        "_gm_basis",
        "_wg_basis",
        "_wg_expr",
    ]

    # Dimension of this representation
    _dim: int
    _j: Union[sym.Integer, sym.Rational]

    # Label of the Stratonovich-Weyl kernel, in range [-1,+1]
    _s: sym.Expr

    _jp: sym.ImmutableSparseMatrix
    _jm: sym.ImmutableSparseMatrix
    _jz: sym.ImmutableSparseMatrix

    _rx: sym.ImmutableDenseMatrix
    _ry: sym.ImmutableDenseMatrix
    _rz: sym.ImmutableSparseMatrix

    _disp: sym.ImmutableDenseMatrix
    _parity: sym.ImmutableSparseMatrix
    _kernel: sym.ImmutableDenseMatrix

    _gm_basis: list[sym.ImmutableSparseMatrix]
    _wg_basis: list[sym.Expr]

    _triu_ids: tuple[
        np.ndarray[tuple[int], np.dtype[np.integer]],
        np.ndarray[tuple[int], np.dtype[np.integer]],
    ]

    _wg_expr: sym.Expr
    _wg_transform: Callable[
        Concatenate[np.typing.ArrayLike, np.typing.ArrayLike, ...],
        np.typing.ArrayLike,
    ]

    @classmethod
    def _new(
        cls, dim: int, s: sym.Expr, **cached_obj: Optional[dict[str, Any]]
    ) -> Su2Group:
        group = object.__new__(Su2Group)

        group._dim = dim
        group._j = (sym.Integer(group._dim) - 1) / 2

        group._s = s

        if cached_obj is not None:
            for key in cls._cached_attrs:
                if key in cached_obj:
                    setattr(group, key, cached_obj[key])

        return group

    def _get_obj(self) -> dict[str, Any]:
        cached_obj: dict[str, Any] = {"dim": self.dim, "s": self.s}

        for key in self._cached_attrs:
            if hasattr(self, key):
                cached_obj[key] = getattr(self, key)

        return cached_obj

    @classmethod
    def _get_cache(cls) -> dict[tuple[int, sym.Expr], Su2Group]:
        if cls._cache is None:

            cached_list: list[dict[str, Any]] = []

            if cls._cache_dir is not None:
                try:
                    with (cls._cache_dir / f"{cls.__name__}.pkl").open("rb") as f:
                        cached_list = pickle.load(f)
                except FileNotFoundError:
                    pass

            cls._cache = {}
            for cached_obj in cached_list:
                try:
                    dim = cached_obj["dim"]
                    s = cached_obj["s"]
                    cls._cache[dim, s] = Su2Group._new(**cached_obj)
                except KeyError:
                    pass

        return cls._cache

    @classmethod
    def _dump_cache(cls) -> None:
        if cls._cache_dir is not None and cls._cache is not None:
            cls._cache_dir.mkdir(exist_ok=True)

            cache = cls._get_cache()
            cached_list = [cache[dim, s]._get_obj() for dim, s in sorted(cache)]

            with (cls._cache_dir / f"{cls.__name__}.pkl").open("wb") as f:
                pickle.dump(cached_list, f)

    def __new__(cls, dim: int, s: Any = 0) -> Su2Group:
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"Value of `dim` should be positive integer")

        if isinstance(s, (int, np.integer)):
            s = sym.Integer(int(s))
        elif isinstance(s, (float, np.floating, sym.Float)):
            s = sym.Rational(float(s)).limit_denominator(1_000_000)
        elif isinstance(s, sym.Expr):
            s = s
        else:
            s: sym.Expr = sym.sympify(s, strict=True)
        if s.free_symbols:
            raise ValueError(f"Value of `s` should be constant")
        if (
            s.is_real != sym.true
            or sym.Gt(s, 1) == sym.true
            or sym.Lt(s, -1) == sym.true
        ):
            raise ValueError(f"Value of `s` should be real number in range [-1,+1]")

        _cache = cls._get_cache()
        if (dim, s) not in _cache:
            _cache[dim, s] = cls._new(dim, s)

        return _cache[dim, s]

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def j(self) -> Union[sym.Integer, sym.Rational]:
        return self._j

    @property
    def s(self) -> sym.Expr:
        return self._s

    @property
    def gell_mann_basis(self) -> list[sym.ImmutableSparseMatrix]:
        if not hasattr(self, "_gm_basis"):
            self._gm_basis = list(_gell_mann_basis(self.dim))

        return self._gm_basis

    def ket(self, n: sym.Basic) -> spin.JzKet:
        return spin.JzKet(self.j, self.j - n)

    def bra(self, n: sym.Basic) -> spin.JzBra:
        return spin.JzBra(self.j, self.j - n)

    def rep_matrix(self, op: spin.SpinOpBase) -> sym.ImmutableSparseMatrix:
        return sym.ImmutableSparseMatrix(
            self.dim,
            self.dim,
            lambda i, j: spin.qapply(self.bra(i) * op * self.ket(j)),
        )

    @property
    def jp(self) -> sym.ImmutableSparseMatrix:
        return self.rep_matrix(spin.Jplus / spin.hbar)

    @property
    def jm(self) -> sym.ImmutableSparseMatrix:
        return self.rep_matrix(spin.Jminus / spin.hbar)

    @property
    def jx(self) -> sym.ImmutableSparseMatrix:
        return (self.jp + self.jm) / sym.Integer(2)

    @property
    def rx(self) -> sym.ImmutableDenseMatrix:
        if not hasattr(self, "_rx"):
            self._rx = sym.ImmutableDenseMatrix(
                sym.simplify(sym.exp(-sym.I * THETA * self.jx))
            )

        return self._rx

    @property
    def jy(self) -> sym.ImmutableSparseMatrix:
        return (self.jp - self.jm) / (sym.Integer(2) * sym.I)

    @property
    def ry(self) -> sym.ImmutableDenseMatrix:
        if not hasattr(self, "_ry"):
            self._ry = sym.ImmutableDenseMatrix(
                sym.simplify(sym.exp(-sym.I * THETA * self.jy))
            )

        return self._ry

    @property
    def jz(self) -> sym.ImmutableSparseMatrix:
        return self.rep_matrix(spin.Jz / spin.hbar)

    @property
    def rz(self) -> sym.ImmutableSparseMatrix:
        if not hasattr(self, "_rz"):
            self._rz = sym.ImmutableSparseMatrix(
                sym.simplify(sym.exp(-sym.I * THETA * self.jz))
            )

        return self._rz

    @property
    def disp(self) -> sym.ImmutableDenseMatrix:
        if not hasattr(self, "_disp"):
            self._disp = self.rz.subs(THETA, PHI) @ self.ry

        return self._disp

    def _parity_diag(self, n: int) -> sym.Expr:
        j = self.j
        return sym.simplify(
            sum(
                (2 * l + 1)
                * cg.CG(j, j - n, l, 0, j, j - n).doit()
                * cg.CG(j, j, l, 0, j, j).doit() ** -self.s
                for l in range(2 * j + 1)
            )
            / (2 * j + 1)
        )

    @property
    def parity(self) -> sym.ImmutableSparseMatrix:
        if not hasattr(self, "_parity"):
            d = self.dim
            self._parity = sym.ImmutableSparseMatrix(
                d, d, {(n, n): self._parity_diag(n) for n in range(d)}
            )

        return self._parity

    @property
    def kernel(self) -> sym.ImmutableDenseMatrix:
        if not hasattr(self, "_kernel"):
            self._kernel = sym.ImmutableDenseMatrix(
                trigsimp(self.disp @ self.parity @ self.disp.H)
            )

        return self._kernel

    @property
    def dmu(self) -> sym.Expr:
        return (2 * self.j + 1) / (4 * sym.pi) * sym.sin(THETA)

    def _wigner_pure(self, psi: sym.NDimArray | sym.MatrixBase) -> sym.Expr:
        psi = sym.ImmutableDenseMatrix(psi).reshape(self.dim, 1).normalized()
        return self._wigner_op(psi @ psi.H)

    def _wigner_op(self, op: sym.NDimArray | sym.MatrixBase) -> sym.Expr:
        op = sym.ImmutableDenseMatrix(op)
        assert op.is_hermitian
        return self._normalized_cos_sin(sym.trace(op @ self.kernel))

    def _normalized_cos_sin(self, x: sym.Expr) -> sym.Expr:
        def _gens(var: sym.Expr, n: int) -> list[sym.Expr]:
            return (
                [sym.S(1)]
                + [sym.cos(k * var) for k in range(1, n)]
                + [sym.sin(k * var) for k in range(1, n)]
            )

        def _decomp(
            x: sym.Expr, gens: list[sym.Expr]
        ) -> tuple[sym.Expr, list[sym.Expr]]:
            xcs = [x.coeff(gen) for gen in gens]
            xc = sum(xc * gen for xc, gen in zip(xcs, gens))

            return sym.simplify(x - xc), xcs

        def _comp(xc0: sym.Expr, xcs: list[sym.Expr], gens: list[sym.Expr]) -> sym.Expr:
            return sum([xc * gen for xc, gen in zip(xcs, gens)], start=xc0)

        assert sym.im(x).is_zero
        x = sym.expand(sym.re(x))

        gens_theta = _gens(THETA, self.dim)[1:]
        gens_phi = _gens(PHI, self.dim)[1:]

        xc0, xcs = _decomp(x, gens_theta)
        xc0 = _comp(*_decomp(xc0, gens_phi), gens_phi)
        xcs = [_comp(*_decomp(xc, gens_phi), gens_phi) for xc in xcs]
        return _comp(xc0, xcs, gens_theta)

    @property
    def wigner_basis(self) -> list[sym.Expr]:
        if not hasattr(self, "_wg_basis"):
            _wg_basis = []
            # for gm in tqdm(
            #     self.gell_mann_basis, desc=f"Wigner basis for Su2Group({self.dim})"
            # ):
            for gm in self.gell_mann_basis:
                _wg_basis += [self._wigner_op(gm)]

            self._wg_basis = _wg_basis

        return self._wg_basis

    @property
    def triu_ids(self) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.integer]],
        np.ndarray[tuple[int], np.dtype[np.integer]],
    ]:
        if not hasattr(self, "_triu_ids"):
            rdx, cdx = np.array(
                [[r, c] for r, c in combinations_with_replacement(range(self.dim), r=2)]
            ).T
            self._triu_ids = rdx, cdx

        return self._triu_ids

    @property
    def wigner_transform_expr(self) -> sym.Expr:
        d = self.dim

        if not hasattr(self, "_wg_expr"):
            rdx, cdx = self.triu_ids
            _op_elts = sym.symarray("o", (d, d), complex=True)
            _op = sym.Matrix.zeros(d, d)

            for r, c in zip(rdx, cdx):
                if r == c:
                    _op[r, r] = sym.re(_op_elts[r, r])
                else:
                    _elt_re = sym.re(_op_elts[r, c])
                    _elt_im = sym.im(_op_elts[r, c])

                    _op[r, c] = _elt_re + sym.I * _elt_im
                    _op[c, r] = _elt_re - sym.I * _elt_im

            assert _op.is_hermitian
            self._wg_expr = self._wigner_op(_op)

        return self._wg_expr

    @property
    def wigner_transform_upper_bound(self) -> sym.Expr:
        return sym.simplify(sym.sqrt(sym.trace(self.parity**2)))

    def wigner_transform(
        self,
        theta: np.typing.ArrayLike,
        phi: np.typing.ArrayLike,
        op: np.typing.ArrayLike,
    ) -> np.ndarray | np.floating:
        d = self.dim
        rdx, cdx = self.triu_ids

        if not hasattr(self, "_wg_transform"):
            _op_triu = sym.symarray("o", (d, d), complex=True)[rdx, cdx]

            _args = (THETA, PHI, *_op_triu)
            assert not self.wigner_transform_expr.free_symbols.difference(_args)
            assert self.wigner_transform_expr.is_real

            self._wg_transform = sym.lambdify(
                _args,
                self.wigner_transform_expr,
                modules=["numpy"],
                cse=True,
                docstring_limit=None,
            )

        op = np.asarray(op)
        assert op.shape[:2] == (d, d)
        op_triu = op[rdx, cdx]
        theta, phi, *op_triu = np.broadcast_arrays(theta, phi, *op_triu)

        result = np.asarray(self._wg_transform(theta, phi, *op_triu))
        return result if result.shape else result[()]


atexit.register(Su2Group._dump_cache)
