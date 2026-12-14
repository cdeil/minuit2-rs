//! Regressions for MINOS intervals near physical parameter limits.

use std::cell::Cell;

use minuit2::{MnHesse, MnMigrad, MnMinos};

#[test]
fn minos_reports_a_profile_that_ends_at_either_limit() {
    for direction in [-1.0, 1.0] {
        let outside = Cell::new(false);
        let f = |p: &[f64]| {
            outside.set(outside.get() || direction * p[0] < 0.0);
            (p[0] - direction * 0.2).powi(2) + (p[1] - 3.0 * p[0]).powi(2)
        };
        let migrad = if direction > 0.0 {
            MnMigrad::new().add_lower_limited("x", 0.2, 0.1, 0.0)
        } else {
            MnMigrad::new().add_upper_limited("x", -0.2, 0.1, 0.0)
        };
        let minimum = migrad.add("nuisance", direction * 0.6, 0.1).minimize(&f);
        let minimum = MnHesse::new().calculate(&f, &minimum);
        assert!(minimum.is_valid());
        outside.set(false);
        let error = MnMinos::new(&f, &minimum).minos(0);

        assert!(!outside.get(), "MINOS evaluated outside the limit");
        assert!(error.is_valid());
        if direction > 0.0 {
            assert!(error.at_lower_limit());
            assert!(!error.at_upper_limit());
            assert!((error.lower_error() + 0.2).abs() < 1e-6);
            assert!((error.upper_error() - 1.0).abs() < 0.01);
            assert!(error.lower().state().parameter(1).value().abs() < 0.01);
        } else {
            assert!(!error.at_lower_limit());
            assert!(error.at_upper_limit());
            assert!((error.lower_error() + 1.0).abs() < 0.01);
            assert!((error.upper_error() - 0.2).abs() < 1e-6);
            assert!(error.upper().state().parameter(1).value().abs() < 0.01);
        }
    }
}

#[test]
fn minos_finds_crossings_inside_limits_when_the_hesse_step_is_too_large() {
    let f = |p: &[f64]| {
        let d = p[0] - 0.4;
        d.powi(2) + 100.0 * d.powi(4)
    };
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.4, 0.1, 0.0)
        .tolerance(1e-6)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let error = MnMinos::new(&f, &minimum).minos(0);
    let half_width = ((401.0_f64.sqrt() - 1.0) / 200.0).sqrt();

    assert!(error.is_valid());
    assert!(!error.at_lower_limit());
    assert!(!error.at_upper_limit());
    assert!((error.lower_error() + half_width).abs() < 1e-4);
    assert!((error.upper_error() - half_width).abs() < 1e-4);
}

#[test]
fn minos_handles_a_poisson_minimum_at_zero_signal() {
    let f = |p: &[f64]| 2.0 * (p[0] - 3.0 * (p[0] / 4.0).ln_1p());
    let minimum = MnMigrad::new()
        .add_lower_limited("signal", 0.25, 0.1, 0.0)
        .tolerance(1e-6)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let error = MnMinos::new(&f, &minimum).minos(0);

    assert!(error.is_valid());
    assert!(error.at_lower_limit());
    assert!(!error.at_upper_limit());
    assert!((error.min() + error.lower_error()).abs() < 1e-10);
    let endpoint = error.min() + error.upper_error();
    assert!((f(&[endpoint]) - minimum.fval() - 1.0).abs() < 1e-4);
}

#[test]
fn minos_marks_an_exhausted_call_budget_at_a_bound() {
    let f = |p: &[f64]| (p[0] - 0.2).powi(2) + (p[1] - 3.0 * p[0]).powi(2);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.2, 0.1, 0.0)
        .add("nuisance", 0.6, 0.1)
        .minimize(&f);
    let crossing = MnMinos::new(&f, &minimum).with_max_calls(1).lower(0);
    assert!(crossing.at_max_fcn());
    assert!(!crossing.is_valid());
}
