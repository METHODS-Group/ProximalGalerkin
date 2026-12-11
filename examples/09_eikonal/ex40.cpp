// SPDX-License-Identifier: BSD-3-Clause
// This is a modified version of example 40 from the MFEM library.
// It has been modified to use Taylor-Hood elements instead of using (H-div,DG)-based elements.
// The license can be found at:
// [../../licenses/LICENSE.MFEM](../../licenses/LICENSE.mfem)
//
//                            MFEM Example 40 (Taylor–Hood version)
//
// Compile with: make ex40
//
// Sample runs: ex40 -step 10.0 -gr 2.0
//
// Description: This example code demonstrates how to use MFEM to solve the
//              eikonal equation,
//
//                      |∇𝑢| = 1 in Ω,  𝑢 = 0 on ∂Ω.
//
//              The viscosity solution of this problem coincides with the unique optimum
//              of the nonlinear program
//
//                   maximize ∫_Ω 𝑢 d𝑥 subject to |∇𝑢| ≤ 1 in Ω, 𝑢 = 0 on ∂Ω,    (⋆)
//
//              which is the foundation for method implemented below.
//
//              Following the proximal Galerkin methodology [1,2] (see also Example
//              36), we construct a Legendre function for the closed unit ball
//              𝐵₁ := {𝑥 ∈ Rⁿ | |𝑥| ≤ 1}. Our choice is the Hellinger entropy,
//
//                    R(𝑥) = −( 1 − |𝑥|² )^{1/2},
//
//              although other choices are possible, each leading to a slightly
//              different algorithm. We then adaptively regularize the optimization
//              problem (⋆) with the Bregman divergence of the Hellinger entropy,
//
//                 maximize  ∫_Ω 𝑢 d𝑥 - αₖ⁻¹ D(∇𝑢,∇𝑢ₖ₋₁)  subject to  𝑢 = 0 on Ω.
//
//              This results in a sequence of functions ( 𝜓ₖ , 𝑢ₖ ),
//
//                      𝑢ₖ → 𝑢,    𝜓ₖ/|𝜓ₖ| → ∇𝑢    as k → ∞,
//
//              defined by the nonlinear saddle-point problems
//
//               Find 𝜓ₖ ∈ L²(Ω)ⁿ and 𝑢ₖ ∈ H¹₀(Ω) such that
//               ( (∇R)⁻¹(𝜓ₖ) , τ ) - ( ∇𝑢ₖ , τ ) = 0                      ∀ τ ∈ L²(Ω)ⁿ
//               ( 𝜓ₖ , ∇v )                     = ( 𝜓ₖ₋₁ , ∇v ) + αₖ ( 1 , v )   ∀ v ∈ H¹₀(Ω)
//
//              where (∇R)⁻¹(𝜓) = 𝜓 / ( 1 + |𝜓|² )^{1/2} and αₖ = α₀rᵏ, where r ≥ 1
//              is a prescribed growth rate. (r = 1 is the most stable.) The
//              saddle-point problems are solved using a damped quasi-Newton method
//              with a tunable regularization parameter 0 ≤ ϵ << 1.
//
//              On a surface Ω ⊂ R³ (here, the Möbius strip), ∇ is the surface
//              gradient and 𝜓ₖ, τ are ambient vector fields in the continuous
//              Taylor–Hood space [H¹]³, which are not tangent to Ω. We therefore use
//              the form above, without integration by parts. The integrated-by-parts
//              form with ( 𝑢ₖ , ∇⋅τ ) and ( ∇⋅𝜓ₖ , v ) is not equivalent for such fields:
//              the surface divergence of the normal part of τ is κ τ⋅n, where
//              κ = ∇⋅n is the curvature, so that form solves |∇𝑢|² + κ²𝑢² ≤ 1 instead.
//
//              [1] Keith, B. and Surowiec, T. (2024) Proximal Galerkin: A structure-
//                  preserving finite element method for pointwise bound constraints.
//                  Foundations of Computational Mathematics, 1–97.
//              [2] Dokken, J., Farrell, P., Keith, B., Papadopoulos, I., and
//                  Surowiec, T. (2025) The latent variable proximal point algorithm
//                  for variational problems with inequality constraints. (To appear.)

#include "mfem.hpp"
#include <fstream>
#include <iostream>

using namespace std;
using namespace mfem;

class IsomorphismCoefficient : public VectorCoefficient
{
protected:
    GridFunction *psi;

public:
    IsomorphismCoefficient(int vdim, GridFunction &psi_)
        : VectorCoefficient(vdim), psi(&psi_) {}

    using VectorCoefficient::Eval;

    void Eval(Vector &V, ElementTransformation &T,
              const IntegrationPoint &ip) override;
};

class DIsomorphismCoefficient : public MatrixCoefficient
{
protected:
    GridFunction *psi;
    real_t eps;

public:
    DIsomorphismCoefficient(int height, GridFunction &psi_, real_t eps_ = 0.0)
        : MatrixCoefficient(height), psi(&psi_), eps(eps_) {}

    void Eval(DenseMatrix &K, ElementTransformation &T,
              const IntegrationPoint &ip) override;
};

// Mixed integrator for ( ∇u , τ ), with u in a scalar H¹ space (trial) and τ in a
// vector H¹ space with SpaceDimension() components (test). Unlike
// GradientIntegrator, it also works on surfaces in R³, where ∇ is the surface
// gradient.
class SurfaceGradientIntegrator : public BilinearFormIntegrator
{
public:
    void AssembleElementMatrix2(const FiniteElement &trial_fe,
                                const FiniteElement &test_fe,
                                ElementTransformation &Trans,
                                DenseMatrix &elmat) override;
};

int main(int argc, char *argv[])
{
    // 1. Parse command-line options.
    const char *mesh_file = "../data/mobius-strip.mesh";
    int order = 1;
    int max_it = 5;
    int ref_levels = 3;
    real_t alpha = 1.0;
    real_t growth_rate = 1.0;
    real_t newton_scaling = 0.8;
    real_t eps = 1e-6;
    real_t tol = 1e-4;
    bool visualization = true;

    OptionsParser args(argc, argv);
    args.AddOption(&order, "-o", "--order",
                   "Finite element order (polynomial degree).");
    args.AddOption(&ref_levels, "-r", "--refs",
                   "Number of h-refinements.");
    args.AddOption(&max_it, "-mi", "--max-it",
                   "Maximum number of iterations");
    args.AddOption(&tol, "-tol", "--tol",
                   "Stopping criteria based on the difference between"
                   "successive solution updates");
    args.AddOption(&alpha, "-step", "--step",
                   "Initial size alpha");
    args.AddOption(&growth_rate, "-gr", "--growth-rate",
                   "Growth rate of the step size alpha");
    args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                   "--no-visualization",
                   "Enable or disable GLVis visualization.");
    args.Parse();
    if (!args.Good())
    {
        args.PrintUsage(cout);
        return 1;
    }
    args.PrintOptions(cout);

    // 2. Read the mesh from the mesh file.
    Mesh mesh(mesh_file, 1, 1);
    int dim = mesh.Dimension();
    int sdim = mesh.SpaceDimension();

    MFEM_ASSERT(mesh.bdr_attributes.Size(),
                "This example does not support meshes"
                " without boundary attributes.")

    // 3. Postprocess the mesh.
    // 3A. Refine the mesh to increase the resolution.
    for (int l = 0; l < ref_levels; l++)
    {
        mesh.UniformRefinement();
    }

    // 3B. Interpolate the geometry after refinement to control geometry error.
    // NOTE: Minimum second-order interpolation is used to improve the accuracy.
    int curvature_order = max(order, 2);
    mesh.SetCurvature(curvature_order);

    // 3C. Rescale the domain.
    GridFunction *nodes = mesh.GetNodes();
    real_t scale = 2;
    *nodes *= scale;

    // 4. Define the Taylor–Hood finite element spaces on the mesh.
    H1_FECollection H1fec1(order + 1, dim);
    H1_FECollection H1fec2(order, dim);
    FiniteElementSpace Hdivfes(&mesh, &H1fec1, sdim);
    FiniteElementSpace L2fes(&mesh, &H1fec2);

    cout << "Number of H(div) dofs: "
         << Hdivfes.GetTrueVSize() << endl;
    cout << "Number of L² dofs: "
         << L2fes.GetTrueVSize() << endl;

    // 5. Define the offsets for the block matrices
    Array<int> offsets(3);
    offsets[0] = 0;
    offsets[1] = Hdivfes.GetVSize();
    offsets[2] = L2fes.GetVSize();
    offsets.PartialSum();

    BlockVector x(offsets), rhs(offsets);
    x = 0.0;
    rhs = 0.0;

    // 6. Define the solution vectors as a finite element grid functions
    //    corresponding to the fespaces.
    GridFunction u_gf, delta_psi_gf;
    delta_psi_gf.MakeRef(&Hdivfes, x, offsets[0]);
    u_gf.MakeRef(&L2fes, x, offsets[1]);

    GridFunction psi_old_gf(&Hdivfes);
    GridFunction psi_gf(&Hdivfes);
    GridFunction u_old_gf(&L2fes);

    // 7. Define initial guesses for the solution variables.
    delta_psi_gf = 0.0;
    psi_gf = 0.0;
    u_gf = 0.0;
    psi_old_gf = psi_gf;
    u_old_gf = u_gf;

    // 8. Prepare for glvis output.
    char vishost[] = "localhost";
    int visport = 19916;
    socketstream sol_sock;
    if (visualization)
    {
        sol_sock.open(vishost, visport);
        sol_sock.precision(8);
    }

    // 9. Coefficients to be used later.
    ConstantCoefficient neg_alpha_cf((real_t)-1.0 * alpha);
    ConstantCoefficient zero_cf(0.0);
    IsomorphismCoefficient Z(sdim, psi_gf);
    DIsomorphismCoefficient DZ(sdim, psi_gf, eps);
    ScalarVectorProductCoefficient neg_Z(-1.0, Z);

    // 10. Assemble constant matrices/vectors to avoid reassembly in the loop.
    LinearForm b0, b1;
    b0.MakeRef(&Hdivfes, rhs.GetBlock(0), 0);
    b1.MakeRef(&L2fes, rhs.GetBlock(1), 0);

    b0.AddDomainIntegrator(new VectorDomainLFIntegrator(neg_Z));
    b1.AddDomainIntegrator(new DomainLFIntegrator(neg_alpha_cf));

    BilinearForm a00(&Hdivfes);
    a00.AddDomainIntegrator(new VectorMassIntegrator(DZ));

    // 𝑢 = 0 on ∂Ω is now an essential boundary condition.
    Array<int> ess_bdr(mesh.bdr_attributes.Max());
    ess_bdr = 1;
    Array<int> ess_tdof_list, ess_dof_marker;
    L2fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
    L2fes.GetEssentialVDofs(ess_bdr, ess_dof_marker);

    // A01 = -( ∇𝑢 , τ ) and A10 = A01ᵀ = -( 𝜓 , ∇v ), with the boundary
    // columns/rows of 𝑢 removed. A11 is the identity on the boundary dofs.
    MixedBilinearForm a01(&L2fes, &Hdivfes);
    a01.AddDomainIntegrator(new SurfaceGradientIntegrator());
    a01.Assemble();
    a01.Finalize();
    SparseMatrix &A01 = a01.SpMat();
    A01 *= -1.0;
    A01.EliminateCols(ess_dof_marker);
    SparseMatrix *A10 = Transpose(A01);

    SparseMatrix A11(L2fes.GetVSize());
    for (int i : ess_tdof_list)
    {
        A11.Set(i, i, 1.0);
    }
    A11.Finalize();

    GridFunction psi_minus_psi_old(&Hdivfes);

    // 11. Iterate.
    int k;
    int total_iterations = 0;
    real_t increment_u = 0.1;
    GridFunction u_tmp(&L2fes);
    for (k = 0; k < max_it; k++)
    {
        u_tmp = u_old_gf;

        mfem::out << "\nOUTER ITERATION " << k + 1 << endl;

        int j;
        for (j = 0; j < 5; j++)
        {
            total_iterations++;

            b0.Assemble();
            b1.Assemble();
            // b1 = -αₖ ( 1 , v ) + ( 𝜓 - 𝜓ₖ₋₁ , ∇v ), and 0 on the boundary.
            psi_minus_psi_old = psi_gf;
            psi_minus_psi_old -= psi_old_gf;
            A10->AddMult(psi_minus_psi_old, b1, -1.0);
            b1.SetSubVector(ess_tdof_list, 0.0);

            a00.Assemble(false);
            a00.Finalize(false);
            SparseMatrix &A00 = a00.SpMat();

            // Construct Schur-complement preconditioner
            Vector A00_diag(a00.Height());
            A00.GetDiag(A00_diag);
            A00_diag.Reciprocal();
            SparseMatrix *S0 = Mult_AtDA(A01, A00_diag);
            SparseMatrix *S = Add(*S0, A11);
            delete S0;

            BlockDiagonalPreconditioner prec(offsets);
            prec.SetDiagonalBlock(0, new DSmoother(A00));
#ifndef MFEM_USE_SUITESPARSE
            prec.SetDiagonalBlock(1, new GSSmoother(*S));
#else
            prec.SetDiagonalBlock(1, new UMFPackSolver(*S));
#endif
            prec.owns_blocks = 1;

            BlockOperator A(offsets);
            A.SetBlock(0, 0, &A00);
            A.SetBlock(1, 0, A10);
            A.SetBlock(0, 1, &A01);
            A.SetBlock(1, 1, &A11);

            MINRES(A, prec, rhs, x, 0, 20000, 1e-12);
            delete S;

            u_tmp -= u_gf;
            real_t Newton_update_size = u_tmp.ComputeL2Error(zero_cf);
            u_tmp = u_gf;

            // Damped Newton update
            psi_gf.Add(newton_scaling, delta_psi_gf);
            a00.Update();

            if (visualization)
            {
                sol_sock << "solution\n"
                         << mesh << u_gf << "window_title 'Discrete solution'"
                         << flush;
            }

            mfem::out << "Newton_update_size = " << Newton_update_size << endl;

            if (Newton_update_size < increment_u)
            {
                break;
            }
        }

        u_tmp = u_gf;
        u_tmp -= u_old_gf;
        increment_u = u_tmp.ComputeL2Error(zero_cf);

        mfem::out << "Number of Newton iterations = " << j + 1 << endl;
        mfem::out << "Increment (|| uₕ - uₕ_prvs||) = " << increment_u << endl;

        u_old_gf = u_gf;
        psi_old_gf = psi_gf;

        if (increment_u < tol || k == max_it - 1)
        {
            break;
        }

        alpha *= max(growth_rate, 1_r);
        alpha = min(alpha, 50_r);
        neg_alpha_cf.constant = -alpha;
    }

    mfem::out << "\n Outer iterations: " << k + 1
              << "\n Total iterations: " << total_iterations
              << "\n Total dofs:       " << Hdivfes.GetTrueVSize() + L2fes.GetTrueVSize()
              << endl;

    delete A10;
    return 0;
}

void IsomorphismCoefficient::Eval(Vector &V, ElementTransformation &T,
                                  const IntegrationPoint &ip)
{
    MFEM_ASSERT(psi != NULL, "grid function is not set");

    Vector psi_vals(vdim);
    psi->GetVectorValue(T, ip, psi_vals);
    real_t norm = psi_vals.Norml2();
    real_t phi = 1.0 / sqrt(1.0 + norm * norm);

    V = psi_vals;
    V *= phi;
}

void DIsomorphismCoefficient::Eval(DenseMatrix &K, ElementTransformation &T,
                                   const IntegrationPoint &ip)
{
    MFEM_ASSERT(psi != NULL, "grid function is not set");
    MFEM_ASSERT(eps >= 0, "eps is negative");

    Vector psi_vals(height);
    psi->GetVectorValue(T, ip, psi_vals);
    real_t norm = psi_vals.Norml2();
    real_t phi = 1.0 / sqrt(1.0 + norm * norm);

    K = 0.0;
    for (int i = 0; i < height; i++)
    {
        K(i, i) = phi + eps;
        for (int j = 0; j < height; j++)
        {
            K(i, j) -= psi_vals(i) * psi_vals(j) * pow(phi, 3);
        }
    }
}

void SurfaceGradientIntegrator::AssembleElementMatrix2(
    const FiniteElement &trial_fe, const FiniteElement &test_fe,
    ElementTransformation &Trans, DenseMatrix &elmat)
{
    const int sdim = Trans.GetSpaceDim();
    const int trial_dof = trial_fe.GetDof();
    const int test_dof = test_fe.GetDof();

    DenseMatrix dshape(trial_dof, sdim);
    Vector shape(test_dof);
    elmat.SetSize(sdim * test_dof, trial_dof);
    elmat = 0.0;

    const IntegrationRule *ir = IntRule;
    if (ir == NULL)
    {
        const int order = Trans.OrderGrad(&trial_fe) + test_fe.GetOrder() +
                          Trans.OrderJ();
        ir = &IntRules.Get(trial_fe.GetGeomType(), order);
    }

    for (int q = 0; q < ir->GetNPoints(); q++)
    {
        const IntegrationPoint &ip = ir->IntPoint(q);
        Trans.SetIntPoint(&ip);
        // On a surface, CalcPhysDShape uses the pseudo-inverse of the
        // Jacobian, so dshape holds the (tangent) surface gradients.
        trial_fe.CalcPhysDShape(Trans, dshape);
        test_fe.CalcPhysShape(Trans, shape);
        const real_t w = ip.weight * Trans.Weight();
        for (int d = 0; d < sdim; d++)
        {
            for (int j = 0; j < test_dof; j++)
            {
                for (int i = 0; i < trial_dof; i++)
                {
                    elmat(d * test_dof + j, i) += w * shape(j) * dshape(i, d);
                }
            }
        }
    }
}
