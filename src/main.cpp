/**
 * CVodeResizeHistory walkthrough: save history -> remap -> resize -> continue
 *
 * Problem: one equation per Gaussian k, but only the "active" ones are
 * integrated (G_k(t) > EPSILON). The active set grows and shrinks over time and
 * components are inserted/removed in the middle of the state vector.
 *
 *   y_k' = G_k'(t) - lambda * (y_k - G_k(t)),   exact solution y_k(t) = G_k(t)
 *
 * The relaxation term makes the system mildly stiff (so Newton + a linear
 * solver are actually exercised) and pulls a badly initialized new component
 * back to the exact solution.
 *
 * Usage: main [mode] [csv file]
 *   mode = full   : never resize, integrate all components (reference)
 *   mode = zero   : resize, new components filled with 0 in the history
 *   mode = exact  : resize, new components filled with the exact G_k(t_i)
 *                   (shows the error of the resize itself, not of the fill)
 *   csv file       : per-step output, default history_<mode>.csv
 *                    (plot it with scripts/plot_history.py)
 *
 * The four steps that matter are marked STEP 1..4 below.
 */

#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_types.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Problem definition
// -----------------------------------------------------------------------------

struct Gaussian
{
  double amplitude, mean, stddev;
};

static double G(const Gaussian& p, double t)
{
  const double z = (t - p.mean) / p.stddev;
  return p.amplitude * std::exp(-0.5 * z * z);
}

static double dG(const Gaussian& p, double t)
{
  return -((t - p.mean) / (p.stddev * p.stddev)) * G(p, t);
}

static const double EPSILON = 1e-3;

struct Problem
{
  std::vector<Gaussian> params;
  double lambda;
  // Global id of the component stored at each position of the state vector.
  // This is the "layout" of every N_Vector CVODE currently sees.
  std::vector<int> active;
};

static int rhs(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  const Problem* P     = static_cast<Problem*>(user_data);
  const sunrealtype* yd = N_VGetArrayPointer(y);
  sunrealtype* fd       = N_VGetArrayPointer(ydot); // write into CVODE's vector
  for (size_t i = 0; i < P->active.size(); ++i)
  {
    const Gaussian& p = P->params[P->active[i]];
    fd[i]             = dG(p, t) - P->lambda * (yd[i] - G(p, t));
  }
  return 0;
}

static int jac(sunrealtype, N_Vector, N_Vector, SUNMatrix J, void* user_data,
               N_Vector, N_Vector, N_Vector)
{
  const Problem* P = static_cast<Problem*>(user_data);
  SUNMatZero(J);
  for (size_t i = 0; i < P->active.size(); ++i)
  {
    SM_ELEMENT_D(J, (sunindextype)i, (sunindextype)i) = -P->lambda;
  }
  return 0;
}

// Which components should be integrated at time t (sorted global ids).
// Replace with your own physics criterion.
static std::vector<int> active_set(const Problem& P, double t, bool all)
{
  std::vector<int> ids;
  for (size_t k = 0; k < P.params.size(); ++k)
  {
    if (all || G(P.params[k], t) > EPSILON) { ids.push_back((int)k); }
  }
  return ids;
}

// -----------------------------------------------------------------------------
// Saved history (owned by the user, NOT by CVODE)
// -----------------------------------------------------------------------------

// One completed step. y and f are stored in the layout of Problem::active.
struct HistoryEntry
{
  sunrealtype t;
  std::vector<sunrealtype> y;
  std::vector<sunrealtype> f;
};

// entries[0] is the newest step (t_n), entries[1] is t_{n-1}, ...
typedef std::deque<HistoryEntry> History;

static void copy_out(N_Vector v, std::vector<sunrealtype>& out)
{
  const sunindextype n = N_VGetLength(v);
  const sunrealtype* d = N_VGetArrayPointer(v);
  out.assign(d, d + n);
}

// STEP 1: after every successful internal step, push (t_n, y_n, f(t_n, y_n))
static void save_step(History& hist, size_t capacity, sunrealtype t, N_Vector y,
                      N_Vector f)
{
  HistoryEntry e;
  e.t = t;
  copy_out(y, e.y);
  copy_out(f, e.f);
  hist.push_front(e);
  while (hist.size() > capacity) { hist.pop_back(); }
}

// Value to use for a component that did not exist at a past time t.
// This is the physics decision CVODE cannot make for you.
typedef double (*FillFn)(const Problem& P, int id, double t);

static double fill_zero(const Problem&, int, double) { return 0.0; }

static double fill_exact(const Problem& P, int id, double t)
{
  return G(P.params[id], t);
}

// STEP 2: map every saved y to the new layout (match components by global id,
// fill new ones), then recompute f so it is consistent with the new y.
// P.active must already be set to new_ids so rhs() uses the new layout.
static void remap_history(History& hist, const std::vector<int>& old_ids,
                          Problem& P, FillFn fill, SUNContext ctx)
{
  const std::vector<int>& new_ids = P.active;

  std::map<int, size_t> old_pos;
  for (size_t i = 0; i < old_ids.size(); ++i) { old_pos[old_ids[i]] = i; }

  for (size_t h = 0; h < hist.size(); ++h)
  {
    HistoryEntry& e = hist[h];

    std::vector<sunrealtype> y_new(new_ids.size());
    for (size_t j = 0; j < new_ids.size(); ++j)
    {
      std::map<int, size_t>::const_iterator it = old_pos.find(new_ids[j]);
      y_new[j] = (it != old_pos.end()) ? e.y[it->second]
                                       : fill(P, new_ids[j], e.t);
    }
    e.y.swap(y_new);

    // Recompute f(t_i, y_i) at the new size instead of remapping old f values
    e.f.assign(new_ids.size(), 0.0);
    N_Vector yv = N_VMake_Serial((sunindextype)e.y.size(), e.y.data(), ctx);
    N_Vector fv = N_VMake_Serial((sunindextype)e.f.size(), e.f.data(), ctx);
    rhs(e.t, yv, fv, &P);
    N_VDestroy(yv); // does not free e.y / e.f (not owned by the N_Vector)
    N_VDestroy(fv);
  }
}

// -----------------------------------------------------------------------------
// Everything whose size depends on the number of equations
// -----------------------------------------------------------------------------

struct SizedObjects
{
  N_Vector y    = nullptr; // solution output vector passed to CVode()
  N_Vector ftmp = nullptr; // scratch for f(t_n, y_n) when saving history
  SUNMatrix A   = nullptr;
  SUNLinearSolver LS = nullptr;
};

static void check(int flag, const char* what)
{
  if (flag < 0)
  {
    throw std::runtime_error(std::string(what) + " failed, flag = " +
                             std::to_string(flag));
  }
}

// Create (or re-create) the size-dependent objects and attach them to CVODE
static void build_sized_objects(void* cvode_mem, SizedObjects& S,
                                const std::vector<sunrealtype>& y0,
                                SUNContext ctx)
{
  const sunindextype n = (sunindextype)y0.size();

  SizedObjects old = S;

  S.y = N_VNew_Serial(n, ctx);
  std::copy(y0.begin(), y0.end(), N_VGetArrayPointer(S.y));
  S.ftmp = N_VClone(S.y);
  S.A    = SUNDenseMatrix(n, n, ctx);
  S.LS   = SUNLinSol_Dense(S.y, S.A, ctx);
  if (!S.y || !S.ftmp || !S.A || !S.LS)
  {
    throw std::runtime_error("allocation failed");
  }

  // Attaching a new linear solver resets all linear-solver options, so set the
  // Jacobian function (and any other CVodeSetLs*/CVodeSetJac* options) again.
  check(CVodeSetLinearSolver(cvode_mem, S.LS, S.A), "CVodeSetLinearSolver");
  check(CVodeSetJacFn(cvode_mem, jac), "CVodeSetJacFn");

  // Only now free the old objects (CVODE no longer references them)
  if (old.LS) { SUNLinSolFree(old.LS); }
  if (old.A) { SUNMatDestroy(old.A); }
  if (old.ftmp) { N_VDestroy(old.ftmp); }
  if (old.y) { N_VDestroy(old.y); }
}

static void free_sized_objects(SizedObjects& S)
{
  if (S.LS) { SUNLinSolFree(S.LS); }
  if (S.A) { SUNMatDestroy(S.A); }
  if (S.ftmp) { N_VDestroy(S.ftmp); }
  if (S.y) { N_VDestroy(S.y); }
  S = SizedObjects();
}

// STEP 3 + 4: hand the remapped history to CVODE, then rebuild solvers etc.
static void resize_cvode(void* cvode_mem, Problem& P, History& hist,
                         const std::vector<int>& new_ids, int qmax, FillFn fill,
                         SizedObjects& S, SUNContext ctx)
{
  // How much history CVODE needs: min(q + 1, qmax) entries
  int q = 0;
  check(CVodeGetLastOrder(cvode_mem, &q), "CVodeGetLastOrder");
  const size_t needed = (size_t)std::min(q + 1, qmax);
  if (hist.size() < needed)
  {
    throw std::runtime_error("not enough saved history to resize");
  }

  // The rebuilt Nordsieck array is scaled by the last internal step, so the
  // saved times must be the actual step points.
  sunrealtype hlast = 0;
  check(CVodeGetLastStep(cvode_mem, &hlast), "CVodeGetLastStep");
  if (hist.size() > 1 &&
      std::fabs((hist[0].t - hist[1].t) - hlast) > 1e-10 * std::fabs(hlast))
  {
    throw std::runtime_error("saved history is not on CVODE's step points");
  }

  const std::vector<int> old_ids = P.active;
  P.active                       = new_ids; // rhs()/jac() now use new layout

  // STEP 2: remap the saved history to the new layout
  remap_history(hist, old_ids, P, fill, ctx);

  // STEP 3: wrap the saved data as arrays of N_Vectors and resize CVODE.
  // CVODE copies what it needs, so the wrappers can be destroyed afterwards.
  const sunindextype n = (sunindextype)new_ids.size();
  std::vector<sunrealtype> t_hist;
  std::vector<N_Vector> y_hist, f_hist;
  for (size_t h = 0; h < hist.size(); ++h)
  {
    t_hist.push_back(hist[h].t);
    y_hist.push_back(N_VMake_Serial(n, hist[h].y.data(), ctx));
    f_hist.push_back(N_VMake_Serial(n, hist[h].f.data(), ctx));
  }

  // Passing every saved entry is fine; CVODE only reads the ones it needs.
  int flag = CVodeResizeHistory(cvode_mem, t_hist.data(), y_hist.data(),
                                f_hist.data(), (int)hist.size(),
                                (int)hist.size());

  for (size_t h = 0; h < hist.size(); ++h)
  {
    N_VDestroy(y_hist[h]);
    N_VDestroy(f_hist[h]);
  }
  check(flag, "CVodeResizeHistory");

  // STEP 4: rebuild everything else that has the old size:
  //  - output vector, linear solver + matrix (+ Jacobian fn), done here
  //  - if you attached your own nonlinear solver: create a new one with S.y and
  //    call CVodeSetNonlinearSolver (CVODE rebuilds only its default Newton)
  //  - if you use vector tolerances: CVodeSVtolerances with a new abstol vector
  //  - if you use constraints: CVodeSetConstraints with a new vector
  build_sized_objects(cvode_mem, S, hist[0].y, ctx);
}

// -----------------------------------------------------------------------------
// Per-step CSV output for plotting
//   event: init | step (after a completed step) | resize (same t, new layout)
//   y<k>:  value of component k, empty when k is not being integrated
// -----------------------------------------------------------------------------

static void write_csv_header(FILE* fp, const Problem& P)
{
  std::fprintf(fp, "event,t,h,q,n");
  for (size_t k = 0; k < P.params.size(); ++k) { std::fprintf(fp, ",y%zu", k); }
  std::fprintf(fp, "\n");
}

static void write_csv_row(FILE* fp, const char* event, double t, double h,
                          int q, const Problem& P,
                          const std::vector<sunrealtype>& y)
{
  std::vector<const sunrealtype*> by_id(P.params.size(), nullptr);
  for (size_t i = 0; i < P.active.size(); ++i) { by_id[P.active[i]] = &y[i]; }

  std::fprintf(fp, "%s,%.17g,%.17g,%d,%zu", event, t, h, q, P.active.size());
  for (size_t k = 0; k < by_id.size(); ++k)
  {
    if (by_id[k]) { std::fprintf(fp, ",%.17g", *by_id[k]); }
    else { std::fprintf(fp, ","); }
  }
  std::fprintf(fp, "\n");
}

// -----------------------------------------------------------------------------
// Driver
// -----------------------------------------------------------------------------

int main(int argc, char* argv[])
{
  const std::string mode = (argc > 1) ? argv[1] : "zero";
  if (mode != "full" && mode != "zero" && mode != "exact")
  {
    std::fprintf(stderr, "usage: %s [full|zero|exact]\n", argv[0]);
    return 1;
  }
  const bool all    = (mode == "full");
  const FillFn fill = (mode == "exact") ? fill_exact : fill_zero;

  const std::string csv_name = (argc > 2) ? argv[2]
                                          : "history_" + mode + ".csv";
  FILE* csv = std::fopen(csv_name.c_str(), "w");
  if (!csv)
  {
    std::fprintf(stderr, "cannot open %s\n", csv_name.c_str());
    return 1;
  }

  SUNContext ctx = nullptr;
  if (SUNContext_Create(SUN_COMM_NULL, &ctx)) { return 1; }

  Problem P;
  P.params = {
    {10.0, 0.0, 10.0}, {1.0, 0.0, 1.0},  {1.0, 1.0, 0.5},  {1.0, 2.0, 1.0},
    {1.0, 3.0, 0.5},   {1.0, 10.0, 5.0}, {1.0, -5.0, 1.0},
  };
  P.lambda = 50.0;

  const double t0 = -10.0, tf = 10.0;
  const int qmax  = 5; // BDF default; history capacity must be >= qmax

  // Initial active set and initial condition (on the exact solution)
  P.active = active_set(P, t0, all);
  std::vector<sunrealtype> y0;
  for (size_t i = 0; i < P.active.size(); ++i)
  {
    y0.push_back(G(P.params[P.active[i]], t0));
  }

  void* cvode_mem = CVodeCreate(CV_BDF, ctx);
  SizedObjects S;
  {
    N_Vector tmp = N_VMake_Serial((sunindextype)y0.size(), y0.data(), ctx);
    check(CVodeInit(cvode_mem, rhs, t0, tmp), "CVodeInit");
    N_VDestroy(tmp);
  }
  check(CVodeSStolerances(cvode_mem, 1e-6, 1e-10), "CVodeSStolerances");
  check(CVodeSetUserData(cvode_mem, &P), "CVodeSetUserData");
  check(CVodeSetMaxOrd(cvode_mem, qmax), "CVodeSetMaxOrd");
  check(CVodeSetStopTime(cvode_mem, tf), "CVodeSetStopTime");
  check(CVodeSetMaxNumSteps(cvode_mem, 100000), "CVodeSetMaxNumSteps");
  build_sized_objects(cvode_mem, S, y0, ctx); // default Newton NLS is used

  // The initial condition is the first history entry
  History hist;
  sunrealtype t = t0;
  rhs(t, S.y, S.ftmp, &P);
  save_step(hist, (size_t)qmax, t, S.y, S.ftmp);

  write_csv_header(csv, P);
  write_csv_row(csv, "init", t, 0.0, 0, P, hist[0].y);

  int nresize = 0;
  while (t < tf)
  {
    // One internal step: on return t == t_n and S.y == y_n exactly
    int flag = CVode(cvode_mem, tf, S.y, &t, CV_ONE_STEP);
    check(flag, "CVode");

    // STEP 1: save this step
    rhs(t, S.y, S.ftmp, &P);
    save_step(hist, (size_t)qmax, t, S.y, S.ftmp);

    {
      sunrealtype hlast = 0;
      int qlast         = 0;
      CVodeGetLastStep(cvode_mem, &hlast);
      CVodeGetLastOrder(cvode_mem, &qlast);
      write_csv_row(csv, "step", t, hlast, qlast, P, hist[0].y);
    }

    if (t >= tf) { break; }

    // Has the set of equations changed?
    std::vector<int> new_ids = active_set(P, t, all);
    if (new_ids != P.active)
    {
      int q;
      CVodeGetLastOrder(cvode_mem, &q);
      std::printf("t = %9.5f  q = %d  resize %zu -> %zu  ids:", t, q,
                  P.active.size(), new_ids.size());
      for (size_t i = 0; i < new_ids.size(); ++i)
      {
        std::printf(" %d", new_ids[i]);
      }
      std::printf("\n");

      resize_cvode(cvode_mem, P, hist, new_ids, qmax, fill, S, ctx);
      ++nresize;

      // State at the same t in the new layout (shows the fill values)
      write_csv_row(csv, "resize", t, 0.0, q, P, hist[0].y);
    }
  }

  // Compare with the exact solution at tf
  long int nst = 0, nfe = 0, netf = 0, nje = 0;
  CVodeGetNumSteps(cvode_mem, &nst);
  CVodeGetNumRhsEvals(cvode_mem, &nfe);
  CVodeGetNumErrTestFails(cvode_mem, &netf);
  CVodeGetNumJacEvals(cvode_mem, &nje); // reset by each CVodeSetLinearSolver

  std::printf("\nmode = %s, t = %g, steps = %ld, rhs evals = %ld, "
              "err test fails = %ld, resizes = %d\n",
              mode.c_str(), t, nst, nfe, netf, nresize);
  std::printf("%4s %22s %22s %12s\n", "id", "y", "exact", "abs err");
  const sunrealtype* yd = N_VGetArrayPointer(S.y);
  for (size_t i = 0; i < P.active.size(); ++i)
  {
    const double ex = G(P.params[P.active[i]], t);
    std::printf("%4d %22.15e %22.15e %12.3e\n", P.active[i], yd[i], ex,
                std::fabs(yd[i] - ex));
  }

  std::fclose(csv);
  std::printf("\nper-step data written to %s\n", csv_name.c_str());

  free_sized_objects(S);
  CVodeFree(&cvode_mem);
  SUNContext_Free(&ctx);
  return 0;
}
