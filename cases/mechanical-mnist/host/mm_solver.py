"""Compile-once Mechanical MNIST uniaxial-extension solver (legacy FEniCS 2019.1.0).

Physics, meshes, elements, quadrature degrees and load schedule are the authors'
(Mechanical-MNIST/generate_dataset/Uniaxial_Extension_FEA_train_FEniCS.py for 'fine',
Mechanical-MNIST-Transfer-Learning/generate_dataset/run_FEA_simulation.py ms=28 for
'coarse'). The ONLY change: the authors bake the 784-pixel bitmap into the UFL
expression as conditionals (so every bitmap recompiles, and every quadrature-point
evaluation walks 784 conditionals). Here the Young's modulus is a Function in a
Quadrature space whose values at each quadrature point are looked up from the
bitmap with numpy. Same point-wise stiffness as the authors' conditionals
(pixel containing the quadrature point), so the discretisation is identical.
"""
import time
import numpy as np
from dolfin import *
from mshr import *
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import ufc_simplex

DISP = [0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
BACK, HIGH, NU = 1.0, 100.0, 0.3
set_log_level(LogLevel.ERROR)


def orient(raw784):
    """authors' reorientation: raw row reshaped (28,28), then data[jj,kk]=raw[27-kk,jj]
    where jj is the x (column) index and kk the y (row) index."""
    imp = np.asarray(raw784, dtype=float).reshape(28, 28)
    data = np.zeros((28, 28))
    for jj in range(28):
        for kk in range(28):
            data[jj, kk] = imp[27 - kk, jj]
    return data  # data[ix, iy]


class Solver:
    def __init__(self, fidelity):
        assert fidelity in ("fine", "coarse")
        self.fidelity = fidelity
        qdeg = 2 if fidelity == "fine" else 1
        pdeg = 2 if fidelity == "fine" else 1
        parameters["form_compiler"]["cpp_optimize"] = True
        parameters["form_compiler"]["representation"] = "uflacs"
        parameters["form_compiler"]["quadrature_degree"] = qdeg
        if fidelity == "fine":
            mesh = generate_mesh(Rectangle(Point(0, 0), Point(28.0, 28.0)), int(28 * 5))
        else:
            mesh = RectangleMesh(Point(0, 0), Point(28.0, 28.0), 28, 28, "right/left")
        self.mesh = mesh
        W = VectorFunctionSpace(mesh, "Lagrange", pdeg)
        self.W = W
        Qe = FiniteElement("Quadrature", mesh.ufl_cell(), degree=qdeg, quad_scheme="default")
        Q = FunctionSpace(mesh, Qe)
        self.Efun = Function(Q)
        # quadrature points per cell -> pixel indices (geometry only; same for every bitmap)
        qr = create_quadrature(ufc_simplex(2), qdeg, "default")
        pts = np.asarray(qr.get_points())  # (nq,2) reference coords
        nq = len(pts)
        coords = mesh.coordinates()
        cells = mesh.cells()
        v0, v1, v2 = coords[cells[:, 0]], coords[cells[:, 1]], coords[cells[:, 2]]
        dm = Q.dofmap()
        self.ncell = len(cells)
        self.nq = nq
        dofs = np.array([dm.cell_dofs(c) for c in range(self.ncell)])
        assert dofs.shape == (self.ncell, nq), dofs.shape
        self.dofs = dofs
        ix = np.zeros((self.ncell, nq), dtype=int)
        iy = np.zeros((self.ncell, nq), dtype=int)
        for q in range(nq):
            xi, eta = pts[q]
            X = (1 - xi - eta) * v0 + xi * v1 + eta * v2
            ix[:, q] = np.clip(np.floor(X[:, 0]).astype(int), 0, 27)
            iy[:, q] = np.clip(np.floor(X[:, 1]).astype(int), 0, 27)
        self.ix, self.iy = ix, iy
        # straddle diagnostic: cells whose quadrature points sit in different pixels
        self.n_straddle = int(np.sum((ix != ix[:, :1]).any(1) | (iy != iy[:, :1]).any(1)))
        # weak form (authors')
        E = self.Efun
        lmbda, mu = (E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))), (E / (2 * (1 + NU)))
        u = Function(W)
        v = TestFunction(W)
        du = TrialFunction(W)
        d = len(u)
        F = variable(Identity(d) + grad(u))
        psi = 0.5 * mu * (inner(F, F) - 3 - 2 * ln(det(F))) + 0.5 * lmbda * (0.5 * (det(F) ** 2 - 1) - ln(det(F)))
        f_int = derivative(psi * dx, u, v)
        J = derivative(f_int, u, du)
        self.u = u
        self.topval = Constant((0.0, 0.0))
        btm = CompiledSubDomain("near(x[1], b)", b=0.0)
        top = CompiledSubDomain("near(x[1], t)", t=28.0)
        bcs = [DirichletBC(W, Constant((0.0, 0.0)), btm), DirichletBC(W, self.topval, top)]
        self.problem = NonlinearVariationalProblem(f_int, u, bcs, J)
        self.nlsolver = NonlinearVariationalSolver(self.problem)
        self.energy_form = psi * dx
        self.compiled = False

    def set_bitmap(self, raw784):
        data = orient(raw784)
        val = data[self.ix, self.iy] / 255.0 * (HIGH - BACK) + BACK
        vec = np.zeros(self.Efun.vector().local_size())
        vec[self.dofs.ravel()] = val.ravel()
        self.Efun.vector().set_local(vec)
        self.Efun.vector().apply("insert")

    def pix_centers(self):
        u = self.u
        out = np.zeros((28, 28, 2))
        for kk in range(28):
            for jj in range(28):
                w = u(jj + 0.5, kk + 0.5)
                out[kk, jj, 0], out[kk, jj, 1] = w[0], w[1]
        return out  # [row=y, col=x, comp]

    def solve(self, raw784, want_field=True):
        """returns dict(energy13, disp(28,28,2) or None, status, seconds)"""
        t0 = time.time()
        self.set_bitmap(raw784)
        self.u.vector().zero()
        psis, status = [], "ok"
        try:
            for dsp in DISP:
                self.topval.assign(Constant((0.0, dsp)))
                self.nlsolver.solve()
                psis.append(assemble(self.energy_form))
        except RuntimeError as e:
            status = "newton_failure: " + str(e).splitlines()[0][:120]
        e = np.full(13, np.nan)
        if status == "ok":
            e = np.asarray(psis) - psis[0]
        disp = self.pix_centers() if (want_field and status == "ok") else None
        return dict(energy13=e, disp=disp, status=status, seconds=time.time() - t0)
