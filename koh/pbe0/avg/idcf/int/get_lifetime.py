#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


# ============================================================
# Input
# ============================================================

def read_input_file(filename):
    """
    Read a table separated by:
        - spaces
        - tabs
        - semicolons
        - mixtures of the above

    A single "-" is interpreted as missing data (NaN).
    """

    df = pd.read_csv(
        filename,
        sep=r"[;\t ]+",
        engine="python",
        comment="#",
        na_values=["-"],
        keep_default_na=True,
    )

    # Remove completely empty columns, e.g. from trailing separators.
    df = df.dropna(axis=1, how="all")

    if df.shape[1] < 2:
        raise ValueError(
            "The input file must contain at least two columns: "
            "one time column and one data column."
        )

    return df


# ============================================================
# Model parameterization
# ============================================================

def softmax_coefficients(a, n_exp):
    """
    Return strictly positive coefficients satisfying

        c_i > 0
        sum_i c_i = 1

    For N exponentials, only N-1 logits are fitted. The final
    logit is fixed to zero because adding the same constant to
    every softmax logit does not change the coefficients.
    """

    if n_exp == 1:
        return np.array([1.0])

    logits = np.concatenate(
        [
            np.asarray(a, dtype=float),
            np.array([0.0]),
        ]
    )

    # Numerically stable softmax
    logits -= np.max(logits)

    weights = np.exp(logits)

    return weights / np.sum(weights)


def unpack_parameters(p, n_exp):
    """
    Convert optimization parameters into physical parameters.

    Coefficients:
        softmax -> c_i > 0 and sum(c_i) = 1

    Lifetimes:
        t_i = exp(log_t_i) -> t_i > 0
    """

    n_coeff_params = n_exp - 1

    coeff_params = p[:n_coeff_params]
    log_t = p[n_coeff_params:]

    c = softmax_coefficients(
        coeff_params,
        n_exp,
    )

    t = np.exp(log_t)

    return c, t


# ============================================================
# Model
# ============================================================

def exponential_model(x, c, t):
    """
    Multi-exponential decay:

        f(x) = sum_i c_i exp(-x / t_i)
    """

    x = np.asarray(x, dtype=float)
    c = np.asarray(c, dtype=float)
    t = np.asarray(t, dtype=float)

    return np.sum(
        c[:, None]
        * np.exp(
            -x[None, :] / t[:, None]
        ),
        axis=0,
    )


def residuals(p, x, y, n_exp):
    c, t = unpack_parameters(
        p,
        n_exp,
    )

    y_fit = exponential_model(
        x,
        c,
        t,
    )

    return y_fit - y


# ============================================================
# Initial guesses
# ============================================================

def manual_trapezoidal_integral(x, y):
    """
    Trapezoidal integration without using np.trapz or
    np.trapezoid, so this works with old and new NumPy versions.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2:
        return np.nan

    dx = np.diff(x)

    return np.sum(
        0.5
        * (y[:-1] + y[1:])
        * dx
    )


def estimate_characteristic_time(x, y):
    """
    Estimate a characteristic decay time for initialization.

    Several strategies are attempted, so this also works when
    the measured data do not decay all the way to exp(-1).
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    positive_dx = np.diff(x)
    positive_dx = positive_dx[positive_dx > 0]

    if len(positive_dx):
        minimum_scale = np.min(positive_dx)
    else:
        minimum_scale = 1.0

    # --------------------------------------------------------
    # 1. Look for y approximately equal to exp(-1)
    # --------------------------------------------------------

    target = np.exp(-1.0)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0)
    )

    if np.any(valid):
        xv = x[valid]
        yv = y[valid]

        if (
            np.min(yv) <= target
            and np.max(yv) >= target
        ):
            idx = np.argmin(
                np.abs(yv - target)
            )

            tau = xv[idx]

            if np.isfinite(tau) and tau > 0:
                return tau

    # --------------------------------------------------------
    # 2. Estimate from log(y)
    #
    # For a single exponential:
    #
    #     log(y) = -x/tau
    #
    # Since f(0)=1, the intercept is constrained to zero.
    # --------------------------------------------------------

    valid_log = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0)
        & (y > 0)
    )

    if np.count_nonzero(valid_log) >= 2:
        xv = x[valid_log]
        log_y = np.log(y[valid_log])

        denominator = np.sum(xv**2)

        if denominator > 0:
            slope = np.sum(
                xv * log_y
            ) / denominator

            if slope < 0:
                tau = -1.0 / slope

                if (
                    np.isfinite(tau)
                    and tau > 0
                ):
                    return tau

    # --------------------------------------------------------
    # 3. Estimate from numerical area over measured range
    # --------------------------------------------------------

    y_area = np.maximum(y, 0.0)

    area = manual_trapezoidal_integral(
        x,
        y_area,
    )

    if (
        np.isfinite(area)
        and area > minimum_scale
    ):
        return area

    # --------------------------------------------------------
    # 4. Final fallback
    # --------------------------------------------------------

    span = np.max(x) - np.min(x)

    if (
        np.isfinite(span)
        and span > 0
    ):
        return span

    return minimum_scale


def make_initial_guess(
    x,
    y,
    n_exp,
    rng,
    randomized=False,
):
    """
    Construct an initial parameter vector.
    """

    tau0 = estimate_characteristic_time(
        x,
        y,
    )

    # --------------------------------------------------------
    # Lifetime guesses
    # --------------------------------------------------------

    if n_exp == 1:
        taus = np.array(
            [tau0],
            dtype=float,
        )

    else:
        # Give the different exponential components initially
        # separated characteristic times.
        taus = np.geomspace(
            tau0 / 5.0,
            tau0 * 5.0,
            n_exp,
        )

    if randomized:
        # Randomly span a broad range around each initial guess.
        taus *= np.exp(
            rng.uniform(
                -2.5,
                2.5,
                size=n_exp,
            )
        )

    taus = np.maximum(
        taus,
        np.finfo(float).tiny,
    )

    # --------------------------------------------------------
    # Coefficient guesses
    #
    # Zero logits correspond to equal coefficients.
    # --------------------------------------------------------

    if n_exp == 1:
        coefficient_parameters = np.empty(0)

    else:
        coefficient_parameters = np.zeros(
            n_exp - 1
        )

        if randomized:
            coefficient_parameters += rng.normal(
                loc=0.0,
                scale=1.5,
                size=n_exp - 1,
            )

    return np.concatenate(
        [
            coefficient_parameters,
            np.log(taus),
        ]
    )


# ============================================================
# Fitting
# ============================================================

def fit_exponentials(
    x,
    y,
    n_exp,
    n_starts=25,
    seed=12345,
):
    """
    Fit an N-exponential decay using multiple starting guesses.

    Constraints are always:

        c_i > 0
        sum(c_i) = 1
        t_i > 0
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    # --------------------------------------------------------
    # Ignore missing/invalid values independently for this
    # particular column.
    # --------------------------------------------------------

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 2 * n_exp:
        raise ValueError(
            f"Only {len(x)} valid points available; "
            f"not enough for a {n_exp}-exponential fit."
        )

    # Sort by time
    order = np.argsort(x)

    x = x[order]
    y = y[order]

    # --------------------------------------------------------
    # Determine lifetime limits.
    #
    # Lifetimes are optimized logarithmically. These are very
    # loose limits intended only to prevent pathological values
    # from destroying numerical optimization.
    # --------------------------------------------------------

    dx = np.diff(x)
    positive_dx = dx[dx > 0]

    if len(positive_dx):
        dx_min = np.min(positive_dx)
    else:
        dx_min = 1.0

    x_span = np.max(x) - np.min(x)

    if not np.isfinite(x_span) or x_span <= 0:
        x_span = dx_min

    tau_min = max(
        dx_min * 1e-5,
        np.finfo(float).tiny,
    )

    tau_max = max(
        x_span,
        dx_min,
    ) * 1e6

    log_tau_min = np.log(tau_min)
    log_tau_max = np.log(tau_max)

    n_coefficient_parameters = n_exp - 1

    lower_bounds = np.concatenate(
        [
            np.full(
                n_coefficient_parameters,
                -np.inf,
            ),
            np.full(
                n_exp,
                log_tau_min,
            ),
        ]
    )

    upper_bounds = np.concatenate(
        [
            np.full(
                n_coefficient_parameters,
                np.inf,
            ),
            np.full(
                n_exp,
                log_tau_max,
            ),
        ]
    )

    rng = np.random.default_rng(seed)

    best_result = None

    # --------------------------------------------------------
    # Multi-start fitting
    #
    # Multi-exponential fits have many local minima, so fitting
    # from several starting points is much more reliable than a
    # single optimization.
    # --------------------------------------------------------

    for start in range(n_starts):

        p0 = make_initial_guess(
            x,
            y,
            n_exp,
            rng,
            randomized=(start > 0),
        )

        # Keep lifetime starting values inside bounds.
        p0[n_coefficient_parameters:] = np.clip(
            p0[n_coefficient_parameters:],
            log_tau_min + 1e-10,
            log_tau_max - 1e-10,
        )

        try:
            result = least_squares(
                residuals,
                p0,
                args=(
                    x,
                    y,
                    n_exp,
                ),
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                method="trf",
                x_scale="jac",
                max_nfev=100000,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )

        except Exception:
            continue

        if (
            best_result is None
            or result.cost < best_result.cost
        ):
            best_result = result

    if best_result is None:
        raise RuntimeError(
            "All optimization attempts failed."
        )

    # --------------------------------------------------------
    # Extract physical parameters
    # --------------------------------------------------------

    c, t = unpack_parameters(
        best_result.x,
        n_exp,
    )

    # Sort components from shortest to longest lifetime.
    component_order = np.argsort(t)

    t = t[component_order]
    c = c[component_order]

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    y_fit = exponential_model(
        x,
        c,
        t,
    )

    residual = y_fit - y

    sse = np.sum(
        residual**2
    )

    rmse = np.sqrt(
        np.mean(
            residual**2
        )
    )

    sst = np.sum(
        (y - np.mean(y)) ** 2
    )

    if sst > 0:
        r_squared = 1.0 - sse / sst
    else:
        r_squared = np.nan

    # Number of independent parameters:
    #
    # N lifetimes +
    # N coefficients -
    # 1 normalization constraint
    #
    # = 2N - 1
    n_parameters = 2 * n_exp - 1
    n_points = len(y)

    if sse > 0:
        aic = (
            n_points
            * np.log(sse / n_points)
            + 2 * n_parameters
        )

        bic = (
            n_points
            * np.log(sse / n_points)
            + n_parameters
            * np.log(n_points)
        )

    else:
        aic = -np.inf
        bic = -np.inf

    # --------------------------------------------------------
    # Integral / average lifetime
    #
    # f(t) = sum_i c_i exp(-t/t_i)
    #
    # Integral from 0 to infinity:
    #
    #     integral f(t) dt
    #       = sum_i c_i t_i
    #
    # Since sum(c_i) = 1, this is the integral lifetime.
    # --------------------------------------------------------

    component_integrals = c * t

    integral_lifetime = np.sum(
        component_integrals
    )

    return {
        "c": c,
        "t": t,
        "component_integrals": component_integrals,
        "integral_lifetime": integral_lifetime,
        "rmse": rmse,
        "r_squared": r_squared,
        "sse": sse,
        "aic": aic,
        "bic": bic,
        "n_points": n_points,
        "success": best_result.success,
        "message": best_result.message,
    }


# ============================================================
# Main program
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Fit every data column to one-, two-, and "
            "three-exponential decay models."
        )
    )

    parser.add_argument(
        "input",
        help=(
            "Input data file. Spaces, tabs, and semicolons "
            "are accepted as separators."
        ),
    )

    parser.add_argument(
        "--x-column",
        default=None,
        help=(
            "Name of the time column. "
            "Default: first column."
        ),
    )

    parser.add_argument(
        "--starts",
        type=int,
        default=25,
        help=(
            "Number of starting guesses for each fit. "
            "Default: 25."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help=(
            "Random seed used for starting guesses. "
            "Default: 12345."
        ),
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    # --------------------------------------------------------
    # Read input
    # --------------------------------------------------------

    df = read_input_file(
        input_path
    )

    if args.x_column is None:
        x_column = df.columns[0]
    else:
        x_column = args.x_column

    if x_column not in df.columns:
        raise ValueError(
            f"Time column '{x_column}' not found.\n"
            f"Available columns: {list(df.columns)}"
        )

    # Convert time column to numeric.
    x_all = pd.to_numeric(
        df[x_column],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    data_columns = [
        column
        for column in df.columns
        if column != x_column
    ]

    print()
    print(
        f"Input:       {input_path}"
    )
    print(
        f"Time column: {x_column}"
    )
    print(
        "Data columns: "
        + ", ".join(data_columns)
    )
    print()

    # --------------------------------------------------------
    # Output curve table.
    #
    # Include original numerical data as well as fitted curves.
    # --------------------------------------------------------

    curves = pd.DataFrame({
        x_column: x_all,
    })

    numeric_columns = {}

    for column in data_columns:

        numeric_columns[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        curves[column] = numeric_columns[column]

    parameter_rows = []

    # ========================================================
    # Process each data column independently
    # ========================================================

    for column_index, column in enumerate(data_columns):

        y_all = numeric_columns[column]

        valid = (
            np.isfinite(x_all)
            & np.isfinite(y_all)
        )

        x = x_all[valid]
        y = y_all[valid]

        n_missing = len(x_all) - len(x)

        print(
            "=" * 78
        )
        print(
            f"Column: {column}"
        )
        print(
            "=" * 78
        )
        print(
            f"Valid data points: {len(x)}"
        )

        if n_missing:
            print(
                f"Ignored missing/invalid points: {n_missing}"
            )

        # ----------------------------------------------------
        # Fit 1, 2, and 3 exponentials
        # ----------------------------------------------------

        for n_exp in (1, 2, 3):

            try:
                result = fit_exponentials(
                    x,
                    y,
                    n_exp=n_exp,
                    n_starts=args.starts,
                    seed=(
                        args.seed
                        + 1000 * column_index
                        + n_exp
                    ),
                )

            except Exception as exc:
                print()
                print(
                    f"{n_exp}-exp fit FAILED: {exc}"
                )
                continue

            c = result["c"]
            t = result["t"]

            component_integrals = result[
                "component_integrals"
            ]

            # ------------------------------------------------
            # Parameter output row
            # ------------------------------------------------

            row = {
                "column": column,
                "model": f"{n_exp}-exp",
                "n_exp": n_exp,
                "n_points": result["n_points"],

                "c1": np.nan,
                "t1": np.nan,
                "c1_t1": np.nan,

                "c2": np.nan,
                "t2": np.nan,
                "c2_t2": np.nan,

                "c3": np.nan,
                "t3": np.nan,
                "c3_t3": np.nan,

                "integral_lifetime":
                    result["integral_lifetime"],

                "RMSE": result["rmse"],
                "R_squared": result["r_squared"],
                "SSE": result["sse"],
                "AIC": result["aic"],
                "BIC": result["bic"],
            }

            for i in range(n_exp):

                row[f"c{i + 1}"] = c[i]

                row[f"t{i + 1}"] = t[i]

                row[f"c{i + 1}_t{i + 1}"] = (
                    component_integrals[i]
                )

            parameter_rows.append(
                row
            )

            # ------------------------------------------------
            # Fitted curve at every valid x coordinate.
            #
            # Rows with invalid x remain NaN.
            # Missing y values do NOT prevent evaluating the
            # fitted curve there.
            # ------------------------------------------------

            curve = np.full(
                len(x_all),
                np.nan,
                dtype=float,
            )

            valid_x = np.isfinite(
                x_all
            )

            curve[valid_x] = exponential_model(
                x_all[valid_x],
                c,
                t,
            )

            curve_name = (
                f"{column}_{n_exp}exp"
            )

            curves[curve_name] = curve

            # ------------------------------------------------
            # Console output
            # ------------------------------------------------

            print()
            print(
                f"{n_exp}-exponential fit:"
            )

            for i in range(n_exp):

                print(
                    f"    c{i + 1} = "
                    f"{c[i]: .10g}"
                    f"    "
                    f"t{i + 1} = "
                    f"{t[i]: .10g}"
                    f"    "
                    f"c{i + 1}*t{i + 1} = "
                    f"{component_integrals[i]: .10g}"
                )

            print(
                f"    sum(c)             = "
                f"{np.sum(c):.12f}"
            )

            print(
                f"    integral/lifetime  = "
                f"{result['integral_lifetime']:.10g}"
            )

            print(
                f"    RMSE               = "
                f"{result['rmse']:.6g}"
            )

            print(
                f"    R^2                = "
                f"{result['r_squared']:.10g}"
            )

            print(
                f"    AIC                = "
                f"{result['aic']:.6g}"
            )

            print(
                f"    BIC                = "
                f"{result['bic']:.6g}"
            )

        print()

    # ========================================================
    # Save results
    # ========================================================

    params = pd.DataFrame(
        parameter_rows
    )

    parameter_file = (
        input_path.parent
        / f"{input_path.stem}_fit_parameters.csv"
    )

    curves_file = (
        input_path.parent
        / f"{input_path.stem}_fit_curves.csv"
    )

    params.to_csv(
        parameter_file,
        index=False,
        float_format="%.12g",
    )

    curves.to_csv(
        curves_file,
        index=False,
        float_format="%.12g",
    )

    print(
        "=" * 78
    )
    print(
        "Finished"
    )
    print(
        "=" * 78
    )

    print(
        f"Parameters: {parameter_file}"
    )

    print(
        f"Curves:     {curves_file}"
    )


if __name__ == "__main__":
    main()

