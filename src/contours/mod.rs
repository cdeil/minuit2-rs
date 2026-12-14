//! `MnContours`: 2D confidence contours.
//!
//! Computes points tracing a contour where `F(x, y) = Fmin + Up` in the
//! `(par_x, par_y)` plane.

pub mod contours_error;

pub use contours_error::ContoursError;

use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::minos::MnMinos;
use crate::minos::function_cross::run_migrad_fixed;
use crate::parameter::MinuitParameter;
use crate::strategy::MnStrategy;

const LEVEL_TOLERANCE: f64 = 0.01;
const REFINEMENT_TOLERANCE: f64 = 0.0001;

/// Compute 2D confidence contours.
/// # Examples
///
/// ```
/// use minuit2::{MnMigrad, MnContours};
/// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
/// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
/// let points = MnContours::new(&f, &minimum).points(0, 1, 4);
/// assert_eq!(points.len(), 4);
/// ```
pub struct MnContours<'a> {
    fcn: &'a dyn FCN,
    minimum: &'a FunctionMinimum,
    strategy: MnStrategy,
}

impl<'a> MnContours<'a> {
    /// Create a new contour calculator.
    pub fn new(fcn: &'a dyn FCN, minimum: &'a FunctionMinimum) -> Self {
        Self {
            fcn,
            minimum,
            strategy: MnStrategy::default(),
        }
    }

    /// Set strategy level.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Compute contour points for parameters `par_x` and `par_y`.
    ///
    /// Requests at least four profiled points. Trials follow rays from the
    /// fitted minimum. The returned contour can be partial if a constrained
    /// fit or crossing search fails.
    /// # Examples
    /// ```
    /// use minuit2::{MnMigrad, MnContours};
    /// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    /// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
    /// let points = MnContours::new(&f, &minimum).points(0, 1, 4);
    /// assert_eq!(points.len(), 4);
    /// ```
    /// # Panics
    /// Panics if either external parameter index is out of range.
    #[must_use]
    pub fn points(&self, par_x: usize, par_y: usize, npoints: usize) -> Vec<(f64, f64)> {
        self.contour(par_x, par_y, npoints).points
    }

    /// Compute full contour with MINOS errors for both axes.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnMigrad, MnContours};
    /// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    /// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
    /// let result = MnContours::new(&f, &minimum).contour(0, 1, 4);
    /// assert_eq!(result.points.len(), 4);
    /// assert_eq!(result.xpar(), 0);
    /// ```
    ///
    /// # Panics
    /// Panics if either external parameter index is out of range.
    #[must_use]
    pub fn contour(&self, par_x: usize, par_y: usize, npoints: usize) -> ContoursError {
        let npoints = npoints.max(4);
        let state = self.minimum.user_state();
        let x = state.parameter(par_x);
        let y = state.parameter(par_y);
        let minos = MnMinos::new(self.fcn, self.minimum).with_strategy(self.strategy.strategy());
        let x_minos = minos.minos_error(par_x);
        let y_minos = minos.minos_error(par_y);
        let mut profile = Profile {
            fcn: self.fcn,
            minimum: self.minimum,
            strategy: MnStrategy::new(self.strategy.strategy().saturating_sub(1)),
            max_calls: 100_usize
                .saturating_mul(npoints.saturating_add(5))
                .saturating_mul(self.minimum.n_variable_params() + 1),
            calls: x_minos.nfcn() + y_minos.nfcn(),
        };
        let mut points = Vec::new();
        if par_x != par_y && x_minos.is_valid() && y_minos.is_valid() {
            let endpoints = [
                (x, x_minos.upper_error()),
                (y, y_minos.upper_error()),
                (x, x_minos.lower_error()),
                (y, y_minos.lower_error()),
            ];
            points = profile.trace(x, y, endpoints, npoints);
        }

        ContoursError {
            par_x,
            par_y,
            points,
            x_minos,
            y_minos,
            nfcn: profile.calls,
        }
    }
}

struct Profile<'a> {
    fcn: &'a dyn FCN,
    minimum: &'a FunctionMinimum,
    strategy: MnStrategy,
    max_calls: usize,
    calls: usize,
}

impl Profile<'_> {
    fn fit(&mut self, fixed: &[(usize, f64)]) -> Option<FunctionMinimum> {
        let remaining = self.max_calls.saturating_sub(self.calls);
        if remaining == 0 {
            return None;
        }
        let result = run_migrad_fixed(
            self.fcn,
            self.minimum,
            fixed,
            &self.strategy,
            0.05,
            remaining,
        );
        self.calls += result.nfcn();
        (result.is_valid() && result.fval().is_finite()).then_some(result)
    }

    fn trace(
        &mut self,
        x: &MinuitParameter,
        y: &MinuitParameter,
        endpoints: [(&MinuitParameter, f64); 4],
        npoints: usize,
    ) -> Vec<(f64, f64)> {
        let up = self.minimum.up();
        if !(up.is_finite() && up > 0.0) {
            return Vec::new();
        }
        let x_span = endpoints[0].1 - endpoints[2].1;
        let y_span = endpoints[1].1 - endpoints[3].1;
        if !(x_span > 0.0 && y_span > 0.0) {
            return Vec::new();
        }
        let mut points = Vec::new();
        for (axis, delta) in endpoints {
            let value = axis.value() + delta;
            if !value.is_finite() || in_limits(axis, value).to_bits() != value.to_bits() {
                return Vec::new();
            }
            let Some(result) = self.fit(&[(axis.number(), value)]) else {
                return Vec::new();
            };
            let error = result.fval() - self.minimum.fval() - up;
            if error.abs() > LEVEL_TOLERANCE * up {
                return Vec::new();
            }
            let state = result.user_state();
            points.push((
                state.parameter(x.number()).value(),
                state.parameter(y.number()).value(),
            ));
        }

        while points.len() < npoints {
            let left = largest_gap(&points, x_span, y_span);
            let right = (left + 1) % points.len();
            let midpoint = (
                points[left].0.midpoint(points[right].0),
                points[left].1.midpoint(points[right].1),
            );
            let Some(point) = self.crossing(x, y, midpoint, up) else {
                break;
            };
            if !splits_gap(points[left], point, points[right], x_span, y_span) {
                break;
            }
            points.insert(left + 1, point);
        }
        points
    }

    // Follow the ray from the fitted minimum through the gap's midpoint.
    // Profile the remaining parameters at every trial and return only a
    // coordinate that was actually fitted at the requested objective level.
    fn crossing(
        &mut self,
        x: &MinuitParameter,
        y: &MinuitParameter,
        midpoint: (f64, f64),
        up: f64,
    ) -> Option<(f64, f64)> {
        let x_dir = midpoint.0 - x.value();
        let y_dir = midpoint.1 - y.value();
        if x_dir == 0.0 && y_dir == 0.0 {
            return None;
        }
        let mut outer = limit_radius(x, x_dir).min(limit_radius(y, y_dir));
        if outer <= 0.0 {
            return None;
        }
        let mut inner = 0.0;
        let mut below = -up;
        let mut above = None;
        let mut radius = 1.0_f64.min(outer);
        let mut best = None;
        let mut best_error = LEVEL_TOLERANCE * up;
        for trial in 0..32 {
            let point = (
                in_limits(x, x.value() + radius * x_dir),
                in_limits(y, y.value() + radius * y_dir),
            );
            let Some(result) = self.fit(&[(x.number(), point.0), (y.number(), point.1)]) else {
                break;
            };
            let increment = result.fval() - self.minimum.fval();
            let error = increment - up;
            // Refine well inside the acceptance window so dense contours
            // improve on their neighboring vertices' chord.
            if error.abs() <= REFINEMENT_TOLERANCE * up {
                return Some(point);
            }
            if trial == 0 && error > 0.0 {
                // A chord outside the level set can lead to another arc.
                // Keep the search on the outward side of an interior chord.
                return None;
            }
            if error.abs() < best_error {
                best = Some(point);
                best_error = error.abs();
            }

            if error > 0.0 {
                outer = radius;
                above = Some(error);
            } else {
                inner = radius;
                below = error;
            }

            if let Some(above) = above {
                let width = outer - inner;
                // Keep interpolation inside the bracket even for skewed profiles.
                radius = inner + width * (-below / (above - below)).clamp(0.1, 0.9);
            } else {
                if radius >= outer {
                    break;
                }
                // Quadratic prediction only selects a trial. Its score is
                // checked by the next constrained fit.
                let growth = if increment > 0.0 {
                    (up / increment).sqrt().clamp(1.05, 2.0)
                } else {
                    2.0
                };
                radius = (radius * growth).min(outer);
            }
        }
        best
    }
}

fn largest_gap(points: &[(f64, f64)], x_span: f64, y_span: f64) -> usize {
    let mut largest = 0.0;
    let mut index = 0;
    for (i, &(x, y)) in points.iter().enumerate() {
        let next = points[(i + 1) % points.len()];
        let distance = ((next.0 - x) / x_span).hypot((next.1 - y) / y_span);
        if distance > largest {
            largest = distance;
            index = i;
        }
    }
    index
}

fn splits_gap(
    left: (f64, f64),
    point: (f64, f64),
    right: (f64, f64),
    x_span: f64,
    y_span: f64,
) -> bool {
    let edge_x = (right.0 - left.0) / x_span;
    let edge_y = (right.1 - left.1) / y_span;
    let from_left_x = (point.0 - left.0) / x_span;
    let from_left_y = (point.1 - left.1) / y_span;
    let fraction =
        (from_left_x * edge_x + from_left_y * edge_y) / (edge_x * edge_x + edge_y * edge_y);

    // Reject refinements that collapse toward either neighboring vertex.
    (0.1..=0.9).contains(&fraction)
}

fn limit_radius(parameter: &MinuitParameter, direction: f64) -> f64 {
    if direction > 0.0 && parameter.has_upper_limit() {
        (parameter.upper_limit() - parameter.value()) / direction
    } else if direction < 0.0 && parameter.has_lower_limit() {
        (parameter.lower_limit() - parameter.value()) / direction
    } else {
        100.0
    }
}

fn in_limits(parameter: &MinuitParameter, value: f64) -> f64 {
    let value = if parameter.has_lower_limit() {
        value.max(parameter.lower_limit())
    } else {
        value
    };
    if parameter.has_upper_limit() {
        value.min(parameter.upper_limit())
    } else {
        value
    }
}
