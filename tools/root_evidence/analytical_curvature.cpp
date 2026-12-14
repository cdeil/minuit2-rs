// Direct seed checks against the pinned standalone ROOT Minuit2 library.
// Keep the objectives in sync with the corresponding Rust seed tests.
#include <Minuit2/AnalyticalGradientCalculator.h>
#include <Minuit2/MinimumSeed.h>

#include <Minuit2/MnFcn.h>
#include <Minuit2/MnSeedGenerator.h>
#include <Minuit2/MnStrategy.h>
#include <Minuit2/MnUserParameterState.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace ROOT::Minuit2;

struct FixedQuadratic : FCNBase {
   double operator()(const std::vector<double> &p) const override
   {
      const auto x = p[0], y = p[1], z = p[2];
      return 2 * x * x + 3 * x * y + 5 * x * z + 7 * y * y + 11 * y * z + 13 * z * z;
   }
   double Up() const override { return 1.; }
   bool HasGradient() const override { return true; }
   std::vector<double> Gradient(const std::vector<double> &p) const override
   {
      const auto x = p[0], y = p[1], z = p[2];
      return {4 * x + 3 * y + 5 * z, 3 * x + 14 * y + 11 * z, 5 * x + 11 * y + 26 * z};
   }
   bool HasHessian() const override { return true; }
   std::vector<double> Hessian(const std::vector<double> &) const override
   {
      return {4., 3., 5., 3., 14., 11., 5., 11., 26.};
   }
};

struct DoubleWell : FCNBase {
   double operator()(const std::vector<double> &p) const override
   {
      const auto x = p[0], y = p[1];
      return (x * x - 1) * (x * x - 1) + 4 * y * y;
   }
   double Up() const override { return 1.; }
   bool HasGradient() const override { return true; }
   std::vector<double> Gradient(const std::vector<double> &p) const override
   {
      const auto x = p[0], y = p[1];
      return {4 * x * (x * x - 1), 8 * y};
   }
   bool HasHessian() const override { return true; }
   std::vector<double> Hessian(const std::vector<double> &p) const override
   {
      return {12 * p[0] * p[0] - 4, 0., 0., 8.};
   }
};

void requireNear(const char *label, double actual, double expected, double tolerance)
{
   if (!(std::abs(actual - expected) <= tolerance)) {
      std::ostringstream error;
      error << std::setprecision(17) << label << ": " << actual << ", expected " << expected;
      throw std::runtime_error(error.str());
   }
}

int main()
try {
   std::cout << std::setprecision(17);
   FixedQuadratic quadratic;
   MnUserParameterState fixed;
   fixed.Add("x", 0., 0.1, -1., 3.);
   fixed.Add("y", 2., 0.1);
   fixed.Add("z", 0.4, 0.1);
   fixed.Fix(1u);
   MnFcn quadraticFcn(quadratic, fixed.Trafo());
   AnalyticalGradientCalculator quadraticCalculator(quadratic, fixed.Trafo());
   const auto fixedSeed = MnSeedGenerator{}(quadraticFcn, quadraticCalculator, fixed, MnStrategy{2});
   const auto &fixedGradient = fixedSeed.Gradient().G2();
   const auto &fixedError = fixedSeed.Error().InvHessian();
   std::cout << "fixed " << fixedSeed.NFcn() << ' ' << fixedGradient(0) << ' ' << fixedGradient(1) << ' '
             << fixedError(0, 0) << ' ' << fixedError(0, 1) << ' ' << fixedError(1, 1) << '\n';

   // At x = 0, J^2 = 3 and x'' = 1 for the [-1, 3] sine transform.
   // The variable Hessian is [[20, 5 sqrt(3)], [5 sqrt(3), 26]].
   requireNear("fixed calls", fixedSeed.NFcn(), 1, 0);
   requireNear("fixed g2 x", fixedGradient(0), 20., 1e-12);
   requireNear("fixed g2 z", fixedGradient(1), 26., 0);
   requireNear("fixed inverse xx", fixedError(0, 0), 26. / 445., 1e-14);
   requireNear("fixed inverse xz", fixedError(0, 1), -5. * std::sqrt(3.) / 445., 1e-14);
   requireNear("fixed inverse zz", fixedError(1, 1), 20. / 445., 1e-14);

   DoubleWell doubleWell;
   MnUserParameterState saddle;
   saddle.Add("x", 0.1, 0.1);
   saddle.Add("y", 0.5, 0.1);
   MnFcn saddleFcn(doubleWell, saddle.Trafo());
   AnalyticalGradientCalculator saddleCalculator(doubleWell, saddle.Trafo());
   const auto saddleSeed = MnSeedGenerator{}(saddleFcn, saddleCalculator, saddle, MnStrategy{1});
   const auto &saddlePoint = saddleSeed.Parameters().Vec();
   const auto &saddleGradient = saddleSeed.Gradient().G2();
   std::cout << "saddle " << saddleSeed.NFcn() << ' ' << saddlePoint(0) << ' ' << saddlePoint(1) << ' '
             << saddleGradient(0) << ' ' << saddleGradient(1) << '\n';

   requireNear("saddle calls", saddleSeed.NFcn(), 8, 0);
   requireNear("saddle x", saddlePoint(0), 0.98612544772332444, 1e-10);
   requireNear("saddle y", saddlePoint(1), 0.5, 0);
   requireNear("saddle g2 x", saddleGradient(0), 12. * saddlePoint(0) * saddlePoint(0) - 4., 1e-12);
   requireNear("saddle g2 y", saddleGradient(1), 8., 0);
}
catch (const std::runtime_error &error) {
   std::cerr << error.what() << '\n';
   return 1;
}
