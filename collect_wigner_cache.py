#!python
import atexit
import sys

import sympy as sym

from wigner.su2_group import Su2Group

atexit.register(Su2Group._dump_cache)


dim_limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
force = "--force" in sys.argv

dim = 2
while True:
    print(dim)

    for s in [0, 1, -1, sym.Rational(1, 2), -sym.Rational(1, 2)]:
        if (
            force
            and Su2Group._cache is not None
            and (dim, sym.sympify(s)) in Su2Group._cache
        ):
            del Su2Group._cache[dim, sym.sympify(s)]

        Su2Group(dim, s).kernel
        Su2Group(dim, s).wigner_basis
        Su2Group(dim, s).wigner_transform_expr

    if dim_limit and dim >= dim_limit:
        break

    dim += 1
