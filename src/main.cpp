/**
 * A simple example of using CVODE to integrate a system of ODEs
 * with variable Number of equations.
 *
 * In this example, we use a set of Gaussian functions with different means and
 * stddevs. At each time step, we evaluate the function values and only keep the
 * non-zero values (> EPSILON)
 */

#include <cvode/cvode.h>
#include <cvode/cvode_diag.h>
#include <nvector/nvector_serial.h>
#include <stdio.h>
#include <stdlib.h>
#include <sundials/sundials_types.h>
#include <sunlinsol/sunlinsol_band.h>
#include <sunlinsol/sunlinsol_spgmr.h>
#include <sunmatrix/sunmatrix_band.h>
#include <sunnonlinsol/sunnonlinsol_newton.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

struct GaussianParameters {
  double amplitude;
  double mean;
  double stddev;
};

typedef struct {
  std::vector<GaussianParameters> params;
  std::vector<size_t> indices;
} *UserData;

static int sun_check_retval(void *returnvalue, const char *funcname, int opt);

int dydt_function(sunrealtype t, N_Vector y, N_Vector dydt, void *data) {
  UserData user_data = (UserData)data;
  size_t reduced_size_ = user_data->indices.size();

  dydt = N_VClone(dydt);
  sunrealtype *dydt_data = N_VGetArrayPointer(dydt);

  // reduced_i
  for (size_t reduced_i = 0; reduced_i < reduced_size_; ++reduced_i) {
    size_t idx = user_data->indices[reduced_i];
    // get the parameters
    const auto &p = user_data->params[idx];

    // standard Gaussian function derivative w.r.t t
    double x = t;
    double exponent =
        -0.5 * ((x - p.mean) / p.stddev) * ((x - p.mean) / p.stddev);
    double gaussian = p.amplitude * exp(exponent);
    // d/dt of gaussian: - (x - mean) / stddev^2 * gaussian
    dydt_data[reduced_i] = -((x - p.mean) / (p.stddev * p.stddev)) * gaussian;
  }
  return 0;
}

#define EPSILON 1e-3

int main() {
  // create 5 GaussianParameters objects with different means and stddevs
  std::vector<GaussianParameters> params = {
      // a very large background
      {10.0, 0.0, 10.0}, {1.0, 0.0, 1.0},  {1.0, 1.0, 0.5},  {1.0, 2.0, 1.0},
      {1.0, 3.0, 0.5},   {1.0, 10.0, 5.0}, {1.0, -5.0, 1.0},
  };

  // we integrate these gaussian functions from -10 to 10 using cvode

  // if the function value is smaller than epsilon, we ignore it in the
  // integration

  const double t_start = -10.0;
  const double t_end = 10.0;
  const double dt = 5;
  double t = t_start;

  int order = 0;  // to store the current order of the method
  size_t last_size = 0;
  std::vector<size_t> last_indices;

  auto sunctx = (SUNContext)NULL;
  int sun_retval;

  /* Create the SUNDIALS context */
  sun_retval = SUNContext_Create(SUN_COMM_NULL, &sunctx);
  if (sun_check_retval(&sun_retval, "SUNContext_Create", 1)) {
    throw std::runtime_error("Failed to create SUNDIALS context.");
  }

  bool is_initialized = false;

  N_Vector y_hist = N_VNew_Serial(0, sunctx);
  N_Vector f_hist = N_VNew_Serial(0, sunctx);

  while (t < t_end) {
    // we evaluate the function values at t+dt until t_end
    // and only keep the non-zero values (> EPSILON)
    std::vector<double> y0;
    // store the indices of the non-zero values
    std::vector<size_t> indices;

    for (size_t i = 0; i < params.size(); ++i) {
      const auto &p = params[i];
      double exponent =
          -0.5 * ((t - p.mean) / p.stddev) * ((t - p.mean) / p.stddev);
      double value = p.amplitude * exp(exponent);
      if (value > EPSILON) {
        y0.push_back(value);
        indices.push_back(i);
      }
    }

    UserData user_data;
    user_data = (UserData)malloc(sizeof *user_data);

    user_data->params = params;
    user_data->indices = indices;

    /* Ask CVODE to do the integration of one timestep*/
    size_t size = y0.size();
    N_Vector y0_nvec_ = N_VNew_Serial(size, sunctx);
    if (sun_check_retval((void *)y0_nvec_, "N_VNew_Serial", 0)) {
      throw std::runtime_error("Failed to create N_VNew_Serial.");
    }

    sunrealtype *y0_nvec_input_data = N_VGetArrayPointer(y0_nvec_);
    // copy the values of y0 to y0_nvec_original's data
    for (size_t i = 0; i < size; i++) {
      y0_nvec_input_data[i] = y0[i];
    }

    void *cvode_mem_;
    if (!is_initialized) {
      // create the cvode memory
      cvode_mem_ = CVodeCreate(CV_BDF, sunctx);
      CVodeInit(cvode_mem_, dydt_function, t, y0_nvec_);

      const double rtol = 1e-6;
      const double atol = 1e-10;
      sun_retval = CVodeSStolerances(cvode_mem_, rtol, atol);
      if (sun_check_retval(&sun_retval, "CVodeSStolerances", 1)) {
        throw std::runtime_error("Failed to set tolerances.");
      }

      sun_retval = CVodeSetUserData(cvode_mem_, user_data);
      if (sun_check_retval(&sun_retval, "CVodeSetUserData", 1)) {
        throw std::runtime_error("Failed to set user data.");
      }

      auto LS = SUNLinSol_SPGMR(y0_nvec_, SUN_PREC_NONE, size, sunctx);
      if (sun_check_retval((void *)LS, "SUNLinSol_SPGMR", 0)) {
        throw std::runtime_error("Failed to create linear solver.");
      }
      SUNLinSol_SPGMRSetGSType(LS, SUN_MODIFIED_GS);

      sun_retval = CVodeSetLinearSolver(cvode_mem_, LS, NULL);
      if (sun_check_retval(&sun_retval, "CVodeSetLinearSolver", 1)) {
        throw std::runtime_error("Failed to set linear solver.");
      }
      auto NLS = SUNNonlinSol_Newton(y0_nvec_, sunctx);
      if (sun_check_retval((void *)NLS, "SUNNonlinSol_Newton", 0)) {
        throw std::runtime_error("Failed to create nonlinear solver.");
      }
      sun_retval = CVodeSetNonlinearSolver(cvode_mem_, NLS);
      if (sun_check_retval(&sun_retval, "CVodeSetNonlinearSolver", 1)) {
        throw std::runtime_error("Failed to set nonlinear solver.");
      }
    } else {
      // if we have

      if (last_size != size) {
        double t_hist[order];
        N_Vector y_hist_new = N_VNew_Serial(size * order, sunctx);
        N_Vector f_hist_new = N_VNew_Serial(size * order, sunctx);

        for (size_t i = 0; i < order; i++) {
          t_hist[i] = t - i * dt;  // assuming last step size is dt
          for (size_t j = 0; j < size; j++) {
            // find the corresponding index in last_indices
            auto it =
                std::find(last_indices.begin(), last_indices.end(), indices[j]);
            if (it != last_indices.end()) {
              size_t idx = std::distance(last_indices.begin(), it);
              N_VGetArrayPointer(y_hist_new)[i * size + j] =
                  N_VGetArrayPointer(y_hist)[i * last_size + idx];
              N_VGetArrayPointer(f_hist_new)[i * size + j] =
                  N_VGetArrayPointer(f_hist)[i * last_size + idx];
            } else {
              // if not found, set to 0
              N_VGetArrayPointer(y_hist_new)[i * size + j] = 0.0;
              N_VGetArrayPointer(f_hist_new)[i * size + j] = 0.0;
            }
          }
        }

        printf("Resizing history from size %zu to %zu\n", last_size, size);
        CVodeResizeHistory(cvode_mem_, t_hist, &y_hist_new, &f_hist_new, order,
                           order);

      } else {
        // do nothing, continue to next step
      }
    }

    double t_next = t + dt;

    N_Vector y_nvec = N_VClone(y0_nvec_);
    int flag = CVode(cvode_mem_, t_next, y_nvec, &t, CV_NORMAL);
    if (flag == CV_SUCCESS) {
      printf("Last order: %d\n", order);
      CVodeGetLastOrder(cvode_mem_, &order);

      double last_step;
      CVodeGetLastStep(cvode_mem_, &last_step);

      for (size_t i = 0; i < order; i++) {
        N_Vector y_hist_order_i = N_VClone(y0_nvec_);
        N_Vector f_hist_order_i = N_VClone(y0_nvec_);

        // get the history at order i
        CVodeGetDky(cvode_mem_, t - i * last_step, 0, y_hist_order_i);

        // since we are using BDF, f_hist is same as y_hist
        CVodeGetDky(cvode_mem_, t - i * last_step, 0, y_hist_order_i);
      }

      last_size = size;
      last_indices = indices;
    }
  }
}

static int sun_check_retval(void *returnvalue, const char *funcname, int opt) {
  int *retval;

  /* Check if SUNDIALS function returned NULL pointer - no memory allocated */

  if (opt == 0 && returnvalue == NULL) {
    fprintf(stderr, "\nSUNDIALS_ERROR: %s() failed - returned NULL pointer\n\n",
            funcname);
    return (1);
  }

  /* Check if retval < 0 */
  else if (opt == 1) {
    retval = (int *)returnvalue;
    if (*retval < 0) {
      fprintf(stderr, "\nSUNDIALS_ERROR: %s() failed with retval = %d\n\n",
              funcname, *retval);
      return (1);
    }
  }

  /* Check if function returned NULL pointer - no memory allocated */
  else if (opt == 2 && returnvalue == NULL) {
    fprintf(stderr, "\nMEMORY_ERROR: %s() failed - returned NULL pointer\n\n",
            funcname);
    return (1);
  }

  return (0);
}
