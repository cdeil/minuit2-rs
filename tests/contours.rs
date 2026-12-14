//! Tests contour points and MINOS errors for quadratic objectives.
use minuit2::MnMinos;
use minuit2::{MnContours, MnHesse, MnMigrad};

/// 2D quadratic: contour points should form approximate ellipse.
#[test]
fn contour_quadratic_ellipse() {
    let quadratic = |p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1];

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&quadratic);

    assert!(result.is_valid());

    let hesse_result = MnHesse::new().calculate(&quadratic, &result);

    let contours = MnContours::new(&quadratic, &hesse_result);
    let contour = contours.contour(0, 1, 8);
    let points = &contour.points;

    // Should have at least 4 points (the cardinal MINOS points)
    assert!(
        points.len() >= 4,
        "contour should have >= 4 points, got {}",
        points.len()
    );

    // All points should be at approximately the same function value: fmin + up
    let up = hesse_result.up();
    let fmin = hesse_result.fval();
    let target = fmin + up;

    assert_eq!(contour.xpar(), 0);
    assert_eq!(contour.ypar(), 1);
    assert!(contour.nfcn() > 0);
    assert!(contour.x_min().is_finite(), "x minimum should be finite");
    assert!(contour.y_min().is_finite(), "y minimum should be finite");

    for (x, y) in points {
        let f = quadratic(&[*x, *y]);
        // Contour points should be approximately at F = fmin + up
        // Allow generous tolerance since contour fitting is approximate
        assert!(
            (f - target).abs() < 0.5 * up,
            "contour point ({x}, {y}) has f={f}, expected ~{target}"
        );
    }
}

/// Correlated 2D quadratic: contour should be tilted ellipse.
#[test]
fn contour_correlated() {
    // f(x,y) = x^2 + y^2 + x*y
    let correlated = |p: &[f64]| p[0] * p[0] + p[1] * p[1] + p[0] * p[1];

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&correlated);

    assert!(result.is_valid());

    let hesse_result = MnHesse::new().calculate(&correlated, &result);

    let contours = MnContours::new(&correlated, &hesse_result);
    let points = contours.points(0, 1, 8);

    assert!(
        points.len() >= 4,
        "contour should have >= 4 points, got {}",
        points.len()
    );

    // Points should not all lie on axis-aligned ellipse (correlation tilts it)
    // Check that at least one point has both x and y non-zero
    let off_axis = points.iter().any(|(x, y)| x.abs() > 0.01 && y.abs() > 0.01);
    assert!(off_axis, "correlated contour should have off-axis points");
}

#[test]
fn contours_points_respect_minimum_cardinal_count() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1]);

    assert!(result.is_valid());

    let hesse_result =
        MnHesse::new().calculate(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1], &result);
    let contours = MnContours::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );

    let points = contours.points(0, 1, 2);
    assert_eq!(points.len(), 4);

    let x_min = hesse_result.user_state().parameter(0).value();
    let y_min = hesse_result.user_state().parameter(1).value();

    let minos = MnMinos::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );
    let x_minos = minos.minos_error(0);
    let y_minos = minos.minos_error(1);

    assert!((points[0].0 - (x_min + x_minos.upper_error())).abs() < 1e-8);
    assert!((points[2].0 - (x_min + x_minos.lower_error())).abs() < 1e-8);
    assert!((points[1].1 - (y_min + y_minos.upper_error())).abs() < 1e-8);
    assert!((points[3].1 - (y_min + y_minos.lower_error())).abs() < 1e-8);
}

#[test]
fn contour_contains_same_points_as_points_call() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1]);

    assert!(result.is_valid());

    let hesse_result =
        MnHesse::new().calculate(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1], &result);
    let contours = MnContours::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );

    let points = contours.points(0, 1, 12);
    let contour = contours.contour(0, 1, 12);
    assert_eq!(points, contour.points);
}

#[test]
fn contour_levels_are_invariant_to_an_objective_offset() {
    for offset in [4.0, -4.0] {
        let f = |p: &[f64]| offset + p[0].powi(2) + 2.0 * p[1].powi(2);
        let minimum = MnMigrad::new()
            .add("x", 0.0, 0.25)
            .add("y", 0.0, 0.25)
            .minimize(&f);
        assert!(minimum.is_valid());
        let points = MnContours::new(&f, &minimum).points(0, 1, 24);

        assert_eq!(points.len(), 24, "offset {offset}");
        for (x, y) in points {
            let increment = f(&[x, y]) - minimum.fval();
            assert!(
                (increment - 1.0).abs() < 0.01,
                "offset {offset}: ({x}, {y}) has increment {increment}"
            );
        }
    }
}

#[test]
fn contour_profiles_a_correlated_nuisance_and_evaluates_reported_points() {
    use std::cell::RefCell;

    let evaluations = RefCell::new(Vec::new());
    let f = |p: &[f64]| {
        evaluations.borrow_mut().push((p[0], p[2], p[3]));
        (2.0 * p[0] + p[2]).powi(2) + (p[2] - p[3]).powi(2) + p[3].powi(2)
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.25)
        .add_const("fixed", 1.0)
        .add("y", 0.0, 0.25)
        .add("z", 0.0, 0.25)
        .minimize(&f);
    assert!(minimum.is_valid());
    let minimum = MnHesse::new().calculate(&f, &minimum);
    evaluations.borrow_mut().clear();

    let result = MnContours::new(&f, &minimum).contour(0, 2, 24);
    assert_eq!(result.points.len(), 24);
    let evaluations = evaluations.borrow();
    assert_eq!(result.nfcn(), evaluations.len());
    for (x, y) in result.points {
        let optimum_z = y / 2.0;
        let increment = (2.0 * x + y).powi(2) + 0.5 * y.powi(2);
        assert!(
            (increment - 1.0).abs() < 0.01,
            "({x}, {y}) has profile increment {increment}"
        );
        assert!(
            evaluations.iter().any(|&(trial_x, trial_y, z)| {
                trial_x.to_bits() == x.to_bits()
                    && trial_y.to_bits() == y.to_bits()
                    && (z - optimum_z).abs() < 0.01
            }),
            "reported point ({x}, {y}) must have a matching profiled evaluation"
        );
    }
}

#[test]
fn contour_returns_only_verified_points_when_a_trial_is_nonfinite() {
    let f = |p: &[f64]| {
        if p[0].abs() > 0.3 && p[1].abs() > 0.3 {
            f64::NAN
        } else {
            p[0].powi(2) + p[1].powi(2)
        }
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.25)
        .add("y", 0.0, 0.25)
        .minimize(&f);
    assert!(minimum.is_valid());
    let points = MnContours::new(&f, &minimum).points(0, 1, 24);

    assert_eq!(points.len(), 4);
    for (x, y) in points {
        assert!((f(&[x, y]) - 1.0).abs() < 0.01);
    }
}

#[test]
fn contour_crosses_a_curved_profile_at_nonunit_error_definition() {
    use std::cell::Cell;

    struct CurvedValley {
        calls: Cell<usize>,
    }

    impl minuit2::FCN for CurvedValley {
        fn value(&self, p: &[f64]) -> f64 {
            self.calls.set(self.calls.get() + 1);
            12.0 + p[0].powi(2) + (p[1] - 0.2 * p[0].powi(2)).powi(2) + (p[2] - 0.5 * p[1]).powi(2)
        }

        fn error_def(&self) -> f64 {
            2.3
        }
    }

    let f = CurvedValley {
        calls: Cell::new(0),
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.25)
        .add("y", 0.0, 0.25)
        .add("z", 0.0, 0.25)
        .minimize(&f);
    assert!(minimum.is_valid());
    let minimum = MnHesse::new().calculate(&f, &minimum);
    f.calls.set(0);
    let result = MnContours::new(&f, &minimum).contour(0, 1, 24);

    assert_eq!(result.points.len(), 24);
    assert_eq!(result.nfcn(), f.calls.get());
    assert!(result.nfcn() < 2_500, "used {} calls", result.nfcn());
    for (x, y) in result.points {
        let increment = x.powi(2) + (y - 0.2 * x.powi(2)).powi(2);
        assert!(
            (increment - minimum.up()).abs() < 0.01 * minimum.up(),
            "({x}, {y}) has profile increment {increment}"
        );
    }
}

#[test]
fn contour_stops_when_a_gap_leads_to_another_arc() {
    let f = |p: &[f64]| {
        7.0 + p[0].powi(2) + (p[1] - 8.0 * p[0].powi(2)).powi(2) + (p[2] - 0.8 * p[1]).powi(2)
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.12)
        .add("y", 0.0, 0.12)
        .add("z", 0.0, 0.12)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let points = MnContours::new(&f, &minimum).points(0, 1, 24);

    assert!(points.len() < 24, "this level set folds across a trial ray");
    for (x, y) in points {
        let increment = x.powi(2) + (y - 8.0 * x.powi(2)).powi(2);
        assert!((increment - 1.0).abs() < 0.01);
    }
}
