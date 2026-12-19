#include <Kokkos_Core.hpp>
#include <SolventKernals/SolventKernals.hpp>
#include <cmath>
#include <iostream>
#include <numbers>
#include <numeric>
#include <limits>
#include <stdexcept>

using namespace libsolvent;
namespace {
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

// Direct Ewald sum, independent of the finite-difference and FFT kernels.
// Tin-foil k=0 convention; the uniform background cancels by neutrality.
double ewald(const SolvationRequest &q, Vec3 p, double alphaL) {
  constexpr double pi = std::numbers::pi;
  double L = q.grid_spacing * q.grid_points, alpha = alphaL / L;
  double phi = 0.;
  for (const auto &a : q.molecule.atoms) {
    const auto u = p - a.position;
    double sum = 0;
    for (int x = -2; x <= 2; ++x)
      for (int y = -2; y <= 2; ++y)
        for (int z = -2; z <= 2; ++z) {
          double r = std::hypot(u.x + x * L, u.y + y * L, u.z + z * L);
          if (x == 0 && y == 0 && z == 0)
            sum +=
                1 / std::max(r, q.rism_minimum_distance) -
                (r > 0 ? std::erf(alpha * r) / r : 2 * alpha / std::sqrt(pi));
          else
            sum += std::erfc(alpha * r) / r;
        }
    for (int x = -9; x <= 9; ++x)
      for (int y = -9; y <= 9; ++y)
        for (int z = -9; z <= 9; ++z) {
          int m = x * x + y * y + z * z;
          if (m)
            sum += std::exp(-pi * pi * m / (alphaL * alphaL)) *
                   std::cos(2 * pi * (x * u.x + y * u.y + z * u.z) / L) /
                   (pi * L * m);
        }
    phi += 14.3996454784255 * a.charge * sum;
  }
  return phi;
}

SolvationRequest dipole(std::size_t n) {
  SolvationRequest q;
  q.model = ModelKind::RISM3D;
  q.parallel.backend = ParallelBackend::Kokkos;
  q.grid_points = n;
  q.grid_spacing = 24. / n;
  q.rism_grid_center = {.3, -.2, .25};
  q.rism_minimum_distance = .8;
  q.molecule.atoms = {{1, .35, 1., {-1.27, 1.12, -.48}},
                      {1, -.35, 1., {1.41, -.42, .93}}};
  q.solvent.rism_sites = {{"A", .01, .02}, {"B", -.01, .02}};
  auto &r = q.solvent.rism_radial_susceptibility;
  r = {1., 24, std::vector<double>(96)};
  for (std::size_t i = 0; i < 24; ++i)
    r.values[i] = r.values[72 + i] = 1;
  q.convergence_threshold = 1e-10;
  return q;
}

void test_pse2() {
  // For X=I, h=c=H(-beta*u). Integrate H directly along a charge
  // scaling path rather than using the on-shell energy expression.
  auto q = dipole(12);
  q.rism_iteration.acceleration = RismAcceleration::DIIS;
  q.rism_mixing = 1.;
  const auto kh = oz_periodic_kh(q);
  const auto r = oz_periodic_pse2(q);
  const std::size_t cells = 12 * 12 * 12;
  double work = 0.;
  const double kt = 8.617333262145e-5 * q.solvent.temperature;
  for (std::size_t i = 0; i < 2*cells; ++i) {
    const auto j = i < cells ? i+cells : i-cells;
    // Opposite site charges: exactly one positive KH branch per cell.
    const double a = kh.rism_direct_correlation[i] >= 0.
                         ? kh.rism_direct_correlation[i] : -kh.rism_direct_correlation[j];
    const double h = a < 0. ? std::expm1(a) : a + .5*a*a;
    const double rho = q.solvent.rism_sites[i/cells].bulk_density;
    check(std::abs(r.rism_total_correlation[i]-h) < 2.e-10 &&
          std::abs(r.rism_direct_correlation[i]-h) < 2.e-10 &&
          std::abs(r.solvent_density[i]-rho*(1.+h)) < 1.e-11, "PSE-2 density");
    work -= kt*rho*std::pow(q.grid_spacing,3)*
            (a < 0. ? std::expm1(a) : a + .5*a*a + a*a*a/6.);
  }
  check(std::abs(r.energy-work) < 1.e-9 && r.energy < kh.energy-1.e-6,
        "PSE-2 on-shell work");
  q.rism_iteration.stationary_energy = true;
  const auto seeded = oz_periodic_pse2(q, {}, kh.rism_direct_correlation);
  check(std::abs(seeded.energy-work) < 1.e-10, "PSE-2 stationary work");
  check(oz_periodic_pse2(q, {}, seeded.rism_direct_correlation).iterations == 1,
        "PSE-2 ignored seed");
  for (const auto &seed : {std::vector<double>{1.},
                           std::vector<double>(2*cells, std::numeric_limits<double>::infinity())}) {
    try {
      (void)oz_periodic_pse2(q, {}, seed);
    } catch (const std::invalid_argument &) { continue; }
    throw std::runtime_error("Invalid PSE-2 seed accepted");
  }
}

double test_field(std::size_t n) {
  const auto q = dipole(n);
  const auto r = oz_periodic_kh(q);
  check(r.converged, "identity response not solved");
  // X=I gives gamma=0. The attractive site is on the linear KH branch.
  auto recovered = [&](std::size_t i) {
    const auto &c = r.rism_direct_correlation;
    return (8.617333262145e-5 * q.solvent.temperature / .01) *
           (c[i] > 0 ? -c[i] : c[n * n * n + i]);
  };
  double mean = 0;
  for (std::size_t i = 0; i < n * n * n; ++i)
    mean += recovered(i);
  check(std::abs(mean / (n * n * n)) < 1e-11, "potential mean");
  double worst = 0, offset = 0;
  auto at = [&](std::size_t i) {
    return (double(i) - .5 * (n - 1)) * q.grid_spacing;
  };
  for (std::size_t j = 0; j < 40; ++j) {
    std::size_t x = j == 1 ? n - 1 : (j * 5) % n, y = j == 1 ? 0 : (j * 7) % n,
                z = j == 1 ? n / 2 : (j * 11) % n;
    if (j == 2) {
      x = n / 2;
      y = n / 2;
      z = n / 2;
    }
    const auto p = q.rism_grid_center + Vec3{at(x), at(y), at(z)};
    const double exact = ewald(q, p, 4.);
    check(std::abs(exact - ewald(q, p, 4.6)) < 1e-10, "Ewald cutoff");
    const double diff = recovered((z * n + y) * n + x) - exact;
    if (j == 0)
      offset = diff;
    worst = std::max(worst, std::abs(diff - offset));
  }
  std::cout << n << " Ewald max potential difference error (eV/e) " << worst
            << std::endl;
  return worst;
}

void test_pair_map(std::size_t n) {
  // Independent asymmetric two-site circular correlation. Reversing the
  // sign of the displacement or interchanging x and z changes this result.
  const auto cells = n*n*n;
  auto a = oz_periodic_kh(dipole(n)), b = a;
  AmberXvvData bulk;
  bulk.sites = {{"A", 0., .02}, {"B", 0., .06}};
  for (std::size_t i = 0; i < 2*cells; ++i) {
    a.rism_direct_correlation[i] = std::sin(.71*i) + .3;
    b.rism_total_correlation[i] = std::cos(.13*i) - .1;
  }
  const auto map = oz_pair_indirect(bulk, a, b, .45);
  check(map.size() == cells, "pair map shape");
  for (auto d : {std::size_t{0}, n*n+2*n+3, cells-1}) {
    double exact = 0.;
    for (std::size_t i = 0; i < 2*cells; ++i) {
      const auto x = (i%n + n - d%n) % n;
      const auto y = ((i/n)%n + n - (d/n)%n) % n;
      const auto z = ((i/n/n)%n + n - d/n/n) % n;
      exact += a.rism_direct_correlation[i] * bulk.sites[i/cells].bulk_density *
               b.rism_total_correlation[(i/cells)*cells + (z*n+y)*n+x];
    }
    check(std::abs(map[d] - exact*.45*.45*.45) < 1.e-12, "pair translation");
  }
  b.rism_total_correlation.pop_back();
  try { (void)oz_pair_indirect(bulk, a, b, .45); }
  catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("short pair field accepted");
}

void test_pair_work() {
  const double kt = 8.617333262145e-5 * 300.;
  auto g = [](double x){return x > 0. ? 1.+x : std::exp(x);};
  for (double x : {-2., 0., 2.})
    for (double gamma : {-3., -.5, 0., .5, 3.}) {
      const auto w = oz_pair_kh(300., gamma, -kt*x);
      check(std::abs(w + kt*std::log(g(x+gamma)/g(x))) < 1.e-15,
            "KH vacuum normalization");
    }
  check(oz_pair_kh(300., 0., -.5) == 0. &&
        std::abs(oz_pair_kh(300., 1.e-18, 1.e10)/kt + 1.e-18) < 1.e-32 &&
        std::abs(oz_pair_kh(300., 1.e-18, -kt)/kt + 5.e-19) < 1.e-32,
        "weak pair limit");
  try { (void)oz_pair_kh(0., .1, -.2); }
  catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("zero temperature accepted");
}

void test_two_grid_field() {
  auto q = dipole(11);
  q.rism_mixing = 1.;
  auto samples = [](std::size_t n) {
    std::vector<double> phi(n*n*(n+18));
    for (std::size_t i=0; i<phi.size(); ++i)
      phi[i] = .09*std::cos(.45*i);
    return phi;
  };
  auto lo = samples(11), hi = samples(22);
  const auto fine = dipole(22);
  const auto expected = oz_kh_field(fine, hi, nullptr, true);
  const auto result = oz_field_two_grid_energy(q, lo, hi, 4);
  check(result.fine_residual<1.e-11 &&
        std::abs(result.energy-expected.energy)<1.e-10 &&
        std::abs(result.direct_moment-expected.direct_moment)<1.e-9 &&
        std::abs(result.cubic_volume-expected.cubic_volume)<1.e-9,
        "external two-grid identity response");
  // A nontrivial chi couples the two levels. Changing atom charges must
  // not alter either level; zero fields must agree with the LJ-only route.
  auto &chi = q.solvent.rism_radial_susceptibility;
  for (std::size_t k=0; k<24; ++k)
    chi.values[24+k] = chi.values[48+k] = .17/(1.+k);
  q.molecule.atoms[0].rism_lj_sigma = 2.2;
  q.molecule.atoms[0].rism_lj_epsilon = .01;
  q.solvent.rism_sites[1].lj_sigma = 1.6;
  q.solvent.rism_sites[1].lj_epsilon = .003;
  const auto selected = oz_field_two_grid_energy(q, lo, hi, 4, {1});
  q.molecule.atoms[0].charge = q.molecule.atoms[1].charge = 0.;
  const auto neutral = oz_field_two_grid_energy(q, lo, hi, 4, {1});
  check(std::abs(neutral.energy-selected.energy)<1.e-12 &&
        neutral.coarse_iterations==selected.coarse_iterations, "double-counted charge");
  std::fill(lo.begin(),lo.end(),0.);
  const auto changed = oz_field_two_grid_energy(q, lo, hi, 4, {1});
  check(changed.coarse_iterations != selected.coarse_iterations ||
        std::abs(changed.energy-selected.energy)>1.e-10,
        "coarse external potential ignored");
  std::fill(hi.begin(),hi.end(),0.);
  const auto empty = oz_field_two_grid_energy(q, lo, hi, 4, {1});
  const auto lj = oz_periodic_two_grid_energy(q, 4, {1});
  check(std::abs(empty.energy-lj.energy)<1.e-12 &&
        std::abs(empty.direct_moment-lj.direct_moment)<1.e-10, "matched WCA reference");
  for (auto *field : {&lo, &hi}) {
    field->pop_back();
    bool failed = false;
    try { (void)oz_field_two_grid_energy(q,lo,hi,4); }
    catch (const std::invalid_argument &) { failed = true; }
    check(failed, "missing field face samples accepted");
    field->push_back(0.);
  }
}

void test_field_derivative(std::size_t n, bool periodic) {
  auto q = dipole(n);
  // Identity susceptibility makes the KH update exact at unit mixing.
  // Avoid amplifying an iterative stopping error by 1/h.
  q.rism_mixing = 1.;
  q.convergence_threshold = 1e-12;
  const auto cells = n*n*n;
  std::vector<double> phi(cells + (periodic ? 18*n*n : 0));
  for (std::size_t i = 0; i < phi.size(); ++i)
    phi[i] = .3 * std::sin(.713*i) + .15 * std::cos(.113*i);
  auto r = oz_kh_field(q, phi, nullptr, periodic);
  check(r.charge.size() == phi.size(), "adjoint field size");
  if (periodic) {
    const auto fields = oz_pair_fields(q, phi);
    check(fields.rism_direct_correlation == r.direct &&
          std::abs(fields.energy-r.energy)<1.e-12, "external monomer pair fields");
  }
  auto seeded = oz_kh_field(q, phi, &r, periodic);
  check(seeded.iterations == 1 && std::abs(seeded.energy-r.energy)<1e-11,
        "field reuse must check the new defect");
  // Perturb interior and ghost samples independently. A scalar charge sum
  // alone cannot detect swapped faces or missing corner contributions.
  for (int exterior = 0; exterior <= int(periodic); ++exterior) {
    auto plus = phi, minus = phi;
    constexpr double h = 1.e-5;
    double analytic = 0;
    for (std::size_t i = 0; i < phi.size(); ++i) {
      if ((i >= cells) != bool(exterior)) continue;
      const double perturb = std::cos(i*.31);
      analytic += r.charge[i]*perturb;
      plus[i] += h*perturb;
      minus[i] -= h*perturb;
    }
    const auto ep = oz_kh_field(q, plus, &r, periodic);
    const auto em = oz_kh_field(q, minus, &r, periodic);
    std::cerr << "field adjoint n=" << n << " periodic=" << periodic
              << " exterior=" << exterior << " analytic=" << analytic
              << " FD=" << (ep.energy-em.energy)/(2*h)
              << " diff=" << (ep.energy-em.energy)/(2*h)-analytic << std::endl;
    check(std::abs(analytic)>1.e-8 &&
          std::abs((ep.energy-em.energy)/(2*h)-analytic)<1.e-8,
          "external KH potential adjoint");
  }
  if (periodic) {
    check(std::abs(std::accumulate(r.charge.begin(), r.charge.end(), 0.))<1e-11,
          "constant offset response");
    for (double &v : phi) v += .2;
    check(std::abs(oz_kh_field(q, phi, nullptr, true).energy-r.energy)<1.e-10,
          "periodic gauge invariance");
  }
  for (bool malformed : {false,true}) {
    if (malformed) phi.pop_back();
    else phi.back() = std::numeric_limits<double>::quiet_NaN();
    try {
      (void)oz_kh_field(q, phi, nullptr, periodic);
    } catch (const std::invalid_argument &) { continue; }
    throw std::runtime_error("Invalid external field accepted");
  }
}

void test_moment_derivative(std::size_t n, bool periodic, bool pse2 = false) {
  const auto solve = pse2 ? &oz_pse2_field : &oz_kh_field;
  auto q = dipole(n);
  auto &b = q.solvent.rism_sites[1];
  // Unequal densities: chi is reciprocal, not symmetric in site indices.
  b.bulk_density *= 2.;
  b.charge *= .5;
  b.lj_sigma = 1.7;
  b.lj_epsilon = .01;
  q.molecule.atoms[0].rism_lj_sigma = 2.4;
  q.molecule.atoms[0].rism_lj_epsilon = .008;
  auto &r = q.solvent.rism_radial_susceptibility;
  for (std::size_t k = 0; k < 24; ++k) {
    r.values[24+k] = .24 / (1. + k);
    r.values[48+k] = .12 / (1. + k);
  }
  q.rism_mixing = 1.;
  q.convergence_threshold = 1.e-13;
  const auto cells = n*n*n;
  std::vector<double> phi(cells + (periodic ? 18*n*n : 0));
  for (std::size_t i = 0; i < phi.size(); ++i)
    phi[i] = .5 * std::sin(.713*i) + .3 * std::cos(.113*i);
  const auto raw = solve(q, phi, nullptr, periodic, {1}, false);
  check(raw.moment_gradient.empty() && !raw.adjoint_iterations, "unrequested moment");
  const auto a = solve(q, phi, &raw, periodic, {1}, true);
  check(a.moment_gradient.size() == phi.size() && a.adjoint_iterations > 1 &&
        a.adjoint_residual <= q.convergence_threshold, "moment adjoint convergence");
  auto limited = q;
  limited.max_iterations = 1;
  bool rejected = false;
  try {
    (void)solve(limited, phi, &raw, periodic, {1}, true);
  } catch (const std::runtime_error &e) {
    rejected = std::string(e.what()).find("moment adjoint") != std::string::npos;
  }
  check(rejected, "reject unconverged adjoint even at converged primal");
  const auto reused = solve(limited, phi, &a, periodic, {1}, true);
  check(reused.adjoint_iterations == 1, "check converged adjoint seed");
  for (int exterior = 0; exterior <= int(periodic); ++exterior) {
    auto plus = phi, minus = phi;
    constexpr double h = 1.e-5;
    double analytic = 0., raw_slope = 0.;
    for (std::size_t i = 0; i < phi.size(); ++i) {
      if ((i >= cells) != bool(exterior)) continue;
      const double perturb = std::cos(i*.31);
      raw_slope += a.charge[i]*perturb;
      analytic += a.moment_gradient[i]*perturb;
      plus[i] += h*perturb;
      minus[i] -= h*perturb;
    }
    const auto ep = solve(q, plus, &a, periodic, {1}, false);
    const auto em = solve(q, minus, &a, periodic, {1}, false);
    check(std::abs((ep.energy - em.energy)/(2*h) - raw_slope) < 2.e-7,
          "raw energy interior or face derivative");
    const double fd = (ep.direct_moment - em.direct_moment)/(2*h);
    check(std::abs(analytic)>1.e-6 && std::abs(fd-analytic)<2.e-7,
          "direct moment interior or face derivative");
  }
}

void test_shifted_oz() {
  auto q = dipole(13);
  q.rism_iteration.acceleration = RismAcceleration::DIIS;
  q.rism_iteration.coefficient_limit = 256.;
  q.rism_mixing = 1.;
  q.convergence_threshold = 1.e-12;
  auto &b = q.solvent.rism_sites[1];
  b.bulk_density *= 2.;
  b.charge *= .5;
  // Reciprocal, nonsymmetric off-diagonal blocks. Include a near-null mode.
  auto &r = q.solvent.rism_radial_susceptibility;
  for (std::size_t k = 0; k < 24; ++k) {
    r.values[24+k] = 1.41 / (1. + k);
    r.values[48+k] = .705 / (1. + k);
  }
  const auto original = oz_periodic_work(q, {}, 0., false);
  for (double shift : {0., .25, .5, 1.}) {
    const auto w = oz_periodic_work(q, {}, shift, false);
    const auto small = oz_periodic_work(q, {}, shift, true);
    check(small.residual <= q.convergence_threshold &&
          std::abs(small.energy - original.energy) < 1.e-10 &&
          std::abs(small.direct_moment - original.direct_moment) < 1.e-8,
          "compact DIIS changed reciprocal work");
    check(w.residual <= q.convergence_threshold &&
          std::abs(w.energy - original.energy) < 1.e-10 &&
          std::abs(w.direct_moment - original.direct_moment) < 1.e-8 &&
          std::abs(w.entropy_volume - original.entropy_volume) < 1.e-8,
          "shift changed reciprocal OZ work");
  }
  for (double shift : {-.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    try {
      (void)oz_periodic_work(q, {}, shift);
      throw std::runtime_error("invalid shift accepted");
    } catch (const std::invalid_argument &) {}
  }
  q.max_iterations = 1;
  bool failed = false;
  try {
    (void)oz_periodic_work(q, {}, .25);
  } catch (const std::runtime_error &) { failed = true; }
  check(failed, "unconverged shifted solution accepted");
  r.values[0] = -.25;
  try {
    (void)oz_periodic_work(q, {}, .25);
  } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("singular shifted response accepted");
}

void test_packing_cycle() {
  auto q = dipole(13);
  q.rism_iteration.acceleration = RismAcceleration::DIIS;
  q.rism_mixing = 1.;
  q.rism_iteration.stationary_energy = true;
  auto &a = q.molecule.atoms.front();
  a.rism_lj_sigma = 2.4;
  a.rism_lj_epsilon = .01;
  for (auto &s : q.solvent.rism_sites) {
    s.lj_sigma = 1.8;
    s.lj_epsilon = .004;
  }
  AmberXvvData v;
  v.sites = q.solvent.rism_sites;
  v.temperature = q.solvent.temperature;
  v.multiplicities = {1, 1};
  v.sites_per_species = {2};
  v.species_charges = {0., 0.};
  v.compressibility = 2.;
  const auto cycle = oz_packing_cycle(q, {1}, 0., false);
  // The integrated moment accumulates local residuals across the box.
  auto tight = q;
  tight.convergence_threshold = 1.e-13;
  tight.rism_iteration.coefficient_limit = 256.;
  const auto transformed = oz_packing_cycle(tight, {1}, .25, false);
  const auto compact = oz_packing_cycle(tight, {1});
  const double energy = oz_solvation_energy(tight, v, -22., 1., {1});
  check(std::abs(energy - transformed.evaluate(v, -22., 1.)) < 1.e-10,
        "default mixed packing energy differs from double");
  check(compact.charged.residual <= tight.convergence_threshold &&
        compact.packing.residual <= tight.convergence_threshold,
        "compressed DIIS precision floor");
  const auto t = oz_lj_tail(q, {1});
  check(t.energy < 0., "nonzero dispersion tail required");
  const auto full = oz_periodic_kh(q, {1});
  const auto work = oz_periodic_work(q, {1});
  check(std::abs(work.energy - cycle.charged.energy) < 1.e-11,
        "shared FFT changed charged energy");
  for (auto &atom : q.molecule.atoms) atom.charge = 0.;
  const auto off = oz_periodic_kh(q, {1});
  const auto pack = oz_periodic_pse2(q, {1});
  const auto cells = q.grid_points*q.grid_points*q.grid_points;
  const double dv = std::pow(q.grid_spacing, 3);
  const auto compare = [&](const OzPeriodicWork &w, const SolvationResult &r) {
    double moment = 0., entropy = 0.;
    for (std::size_t i = 0; i < cells; ++i) {
      moment += .02*(r.rism_direct_correlation[i]+r.rism_direct_correlation[i+cells]);
      const double g = 1.+.5*(r.rism_total_correlation[i]+r.rism_total_correlation[i+cells]);
      if (g < 1.) entropy += g <= 0. ? 1. : 1.-g*g+2.*g*std::log(g);
    }
    check(w.residual <= q.convergence_threshold && w.iterations > 0 &&
          std::abs(w.energy-r.energy-t.energy)<1.e-10 &&
          std::abs(w.direct_moment-dv*moment-t.direct_moment)<1.e-10 &&
          std::abs(w.cubic_volume-oz_cubic_volume(v,r,q.grid_spacing))<1.e-9 &&
          std::abs(w.entropy_volume-dv*entropy)<1.e-9, "compact OZ work");
  };
  compare(cycle.charged, full);
  compare(cycle.uncharged, off);
  compare(cycle.packing, pack);
  compare(transformed.charged, full);
  compare(transformed.uncharged, off);
  compare(transformed.packing, pack);
  compare(compact.charged, full);
  compare(compact.uncharged, off);
  compare(compact.packing, pack);
  const auto &p = cycle.packing;
  const auto &l = cycle.uncharged;
  const auto &c = cycle.charged;
  const auto ref = OzInsertionReference::tagged(v, p.direct_moment, p.entropy_volume, -22., 1.);
  const double expected = ref.evaluate(p.energy,p.direct_moment)
      + oz_pressure(v,c.energy,c.direct_moment).pcplus
      - oz_pressure(v,l.energy,l.direct_moment).pcplus;
  check(std::abs(cycle.evaluate(v,-22.,1.)-expected)<1.e-12, "mixed packing cycle");
  const auto neutral = oz_packing_cycle(q,{1}, 0., false);
  check(neutral.charged.energy == neutral.uncharged.energy &&
        std::abs(neutral.evaluate(v,-22.,1.)-ref.evaluate(p.energy,p.direct_moment))<1.e-12,
        "neutral guest must use only packing work");
  q.max_iterations = 1;
  try {
    (void)oz_packing_cycle(q,{1});
  } catch (const std::runtime_error &) { return; }
  throw std::runtime_error("unconverged packing work accepted");
}

void test_wca() {
  // With X=I and a repulsive field, KH is exactly the ideal gas
  // Boltzmann density. Use an independent LJ formula and a shifted mesh.
  constexpr std::size_t n = 16, cells = n*n*n;
  auto q = dipole(n);
  auto &a = q.molecule.atoms[0];
  a.rism_lj_sigma = 2.4;
  a.rism_lj_epsilon = .01;
  auto &site = q.solvent.rism_sites[0];
  site.lj_sigma = 1.8;
  site.lj_epsilon = .004;
  const double kt = 8.617333262145e-5 * q.solvent.temperature;
  const auto ref = oz_wca_cavity(q);
  const double eps = std::sqrt(a.rism_lj_epsilon * site.lj_epsilon);
  const double sigma = (a.rism_lj_sigma + site.lj_sigma)/2;
  double sum = 0;
  for (std::size_t k = 0; k < cells; ++k) {
    auto x = [&](std::size_t j) { return (j - .5*(n-1))*q.grid_spacing; };
    auto r = q.rism_grid_center + Vec3{x(k%n),x(k/n%n),x(k/n/n)} - a.position;
    double d = std::max(std::hypot(r.x,r.y,r.z), q.rism_minimum_distance);
    double u = d < sigma * std::exp2(1./6)
        ? 4*eps*(std::pow(sigma/d,12)-std::pow(sigma/d,6)) + eps : 0.;
    double c = std::expm1(-u/kt);
    check(std::abs(ref.rism_direct_correlation[k]-c)<2.e-9 &&
          std::abs(ref.rism_direct_correlation[k+cells])<2.e-9,
          "WCA pair density or charge leak");
    sum -= kt * c * site.bulk_density * std::pow(q.grid_spacing,3);
  }
  check(sum > 0 && std::abs(sum-ref.energy)<1.e-9, "ideal cavity work");
  q.molecule.atoms[0].charge = q.molecule.atoms[1].charge = 0;
  const auto selected = oz_periodic_kh(q,{0});
  check(std::abs(oz_periodic_pse2(q,{0}).energy-ref.energy)<1.e-10,
        "PSE-2 modified depleted WCA branch");
  check(std::abs(selected.energy-ref.energy)<1.e-10, "WCA site selection");
  check(oz_periodic_kh(q,{1}).energy < ref.energy-1.e-5, "LJ attraction missing");
  check(oz_lj_tail(q,{0}).energy == 0 && oz_lj_tail(q,{1}).energy < 0,
        "WCA contact must not contribute a dispersion tail");
  const auto field = oz_kh_field(q,std::vector<double>(cells),nullptr,false,{0});
  check(std::abs(field.energy-ref.energy)<1.e-10, "external WCA field");
  AmberXvvData bulk;
  bulk.sites = q.solvent.rism_sites;
  const auto periodic = oz_kh_field(q,std::vector<double>(cells+18*n*n),nullptr,true,{0});
  const double volume = oz_cubic_volume(bulk,ref,q.grid_spacing);
  check(volume > 0 && std::abs(field.cubic_volume-volume)<1e-9 &&
        std::abs(periodic.cubic_volume-volume)<1e-9, "KH field depletion before adjoint");
  const auto cycle = oz_periodic_two_grid_energy(q,4,{0});
  auto fine = q;
  fine.grid_points *= 2;
  fine.grid_spacing /= 2;
  const auto fine_result = oz_wca_cavity(fine);
  check(std::abs(cycle.cubic_volume-oz_cubic_volume(bulk,fine_result,fine.grid_spacing))<1e-9,
        "KH two-grid cubic depletion");
  check(std::abs(cycle.energy-fine_result.energy)<1.e-9,
        "missing WCA on a multigrid level");
  for (bool tail : {false,true}) {
    try {
      if (tail) (void)oz_lj_tail(q,{2});
      else (void)oz_periodic_kh(q,{2});
    } catch (const std::invalid_argument &) { continue; }
    throw std::runtime_error("invalid WCA index accepted");
  }
  q.rism_grid_center.x = a.position.x + 10.;
  try {
    (void)oz_lj_tail(q,{0});
  } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("truncated WCA contact silently ignored");
}

void reject(SolvationRequest q) {
  try {
    (void)oz_periodic_kh(q);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("Invalid periodic request accepted");
}
void test_fragment_insertion() {
  auto q = dipole(16);
  q.solvent.rism_compressibility = 2.;
  auto &site = q.solvent.rism_sites[0];
  site.lj_sigma = 2.;
  site.lj_epsilon = .004;
  for (auto &a : q.molecule.atoms) {
    a.charge = 0;
    a.rism_lj_sigma = 2.4;
    a.rism_lj_epsilon = .01;
  }
  // Two identical, separated cores on a translated grid.
  q.molecule.atoms[0].position = q.rism_grid_center + Vec3{-6., 0., 0.};
  q.molecule.atoms[1].position = q.rism_grid_center + Vec3{6., 0., 0.};
  AmberXvvData v;
  v.temperature = q.solvent.temperature;
  v.compressibility = q.solvent.rism_compressibility;
  v.sites = q.solvent.rism_sites;
  v.multiplicities = {1, 1};
  v.sites_per_species = {2};
  v.species_charges = {0., 0.};
  const auto r = oz_periodic_kh(q, {0});
  const auto pair = oz_fragment_insertion(v, q, r, {0, 1}, {0});
  auto one = q;
  one.molecule.atoms.pop_back();
  const auto single = oz_fragment_insertion(v, one, oz_periodic_kh(one, {0}), {0}, {0});
  check(std::abs(pair.energy - 2 * single.energy) < 1.e-10 &&
        std::abs(pair.global_energy - 2 * single.energy) > 1.e-6,
        "independent symmetric WCA cavities");
  const auto field = oz_kh_field(q, std::vector<double>(16*16*(16+18)), nullptr, true, {0});
  const auto external = oz_field_fragment_insertion(v, q, field, {0, 1}, {0});
  check(std::abs(pair.energy - external.energy) < 1.e-10 &&
        std::abs(pair.moments[0] + pair.moments[1] - field.direct_moment) < 1.e-10,
        "external and atomic fragment routes");
  // Break symmetry and include an exterior integral. Check relabeling and
  // each tail separately against a direct atom-by-atom calculation.
  q.molecule.atoms[1].position.y += 2.;
  q.molecule.atoms[1].rism_lj_epsilon *= 2.;
  const auto full = oz_periodic_kh(q);
  const auto local = oz_fragment_insertion(v, q, full, {0, 1});
  const auto swapped = oz_fragment_insertion(v, q, full, {1, 0});
  const auto global = oz_fragment_insertion(v, q, full, {0, 0});
  check(std::abs(swapped.energy - local.energy) < 1.e-14 &&
        local.moments[1] == swapped.moments[0] &&
        std::abs(local.moments[1] - local.moments[0]) > 1.e-5 &&
        std::abs(global.energy - local.global_energy) < 1.e-12,
        "fixed fragments must not depend on label order");
  auto blank = full;
  std::fill(blank.rism_direct_correlation.begin(), blank.rism_direct_correlation.end(), 0.);
  const auto outside = oz_fragment_insertion(v, q, blank, {0, 1});
  for (std::size_t i = 0; i < 2; ++i) {
    one.molecule.atoms[0] = q.molecule.atoms[i];
    check(std::abs(outside.moments[i] - oz_lj_tail(one).direct_moment) < 1.e-14,
          "wrong fragment LJ tail");
  }
  // Probe just one translated cell to test the x-fastest layout and the
  // weights, including the distance floor and unequal well depths.
  auto three = q;
  auto &atoms = three.molecule.atoms;
  atoms.push_back(atoms.front());
  const Vec3 cell = q.rism_grid_center + Vec3{2.25, -.75, 3.75};
  atoms[0].position = cell;
  atoms[1].position = cell + Vec3{0., 1., 0.};
  atoms[2].position = cell + Vec3{0., 0., -2.};
  auto probe = blank;
  probe.rism_direct_correlation[9 + 16 * (7 + 16 * 10)] = -1.;
  const auto tri = oz_fragment_insertion(v, three, probe, {0, 1, 2}, {0});
  const double scales[] = {std::pow(.8, -6), std::sqrt(2.), 1./64};
  for (std::size_t i = 0; i < 3; ++i) {
    const double predicted = -.02 * std::pow(1.5, 3) * scales[i] /
                             (scales[0] + scales[1] + scales[2]);
    check(std::abs(tri.moments[i] - predicted) < 1.e-14, "three-fragment cell weights");
  }
  auto reject = [&](const auto &request, const auto &result, std::vector<std::size_t> ids) {
    try {
      (void)oz_fragment_insertion(v, request, result, ids);
    } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Invalid fragment input accepted");
  };
  reject(q, full, {});
  reject(q, full, {1, 1});
  reject(q, full, {0, 2});
  blank.rism_direct_correlation.pop_back();
  reject(q, blank, {0, 1});
  q.molecule.atoms[0].charge = .1;
  q.molecule.atoms[1].charge = -.1;
  reject(q, full, {0, 1});
}

void pressure_reference() {
  AmberXvvData v;
  v.temperature = 300.;
  v.compressibility = 2.;
  v.multiplicities = {1, 2};
  v.sites_per_species = {2};
  v.species_charges = {0., 0.};
  v.sites = {{"O", -.8, .033}, {"H", .4, .066}};
  const double p = .5 * 8.617333262145e-5 * 300. * (.5 + .033);
  const auto blank = oz_pressure(v, 0., 0.);
  check(blank.insertion_pcplus == 0. && std::abs(blank.pcplus + 2.*p) < 1.e-15 &&
        blank.partial_volume == 2. && blank.excess_volume == 0., "uncoupled PC+");
  const auto a = oz_pressure(v, 1., -40.);
  const auto b = oz_pressure(v, .2, -10.);
  const auto ab = oz_pressure(v, 1.2, -50.);
  check(std::abs(a.excess_pressure - p) < 1.e-15 && a.partial_volume == 82. &&
        a.excess_volume == 80. && std::abs(a.pcplus - (1. - 82.*p)) < 1.e-15 &&
        std::abs(a.insertion_pcplus - (1. - 80.*p)) < 1.e-15, "PC+ units and site multiplicity");
  check(std::abs(a.insertion_pcplus + b.insertion_pcplus - ab.insertion_pcplus) < 1.e-14,
        "independent insertion additivity");
  check(oz_pressure(v, 0., 1.e-20).excess_volume == -2.e-20, "weak coupling");
  const double kt = 8.617333262145e-5 * v.temperature;
  const double expected = 1. - kt * (.5-.033)/2 * 80 * (1. - std::exp(-.033*80))
                             - kt * .033 * 81.;
  check(std::abs(oz_collective_insertion(v,1.,-40.,81.)-expected)<1e-14,
        "molecular/site pressure split");
  const OzInsertionReference ref(v, -40., 81.);
  check(std::abs(ref.site_work() - kt*.033*81.) < 1.e-14 &&
        std::abs(ref.molecular_work() + ref.site_work() + expected - 1.) < 1.e-14,
        "reference pressure components");
  check(std::abs(ref.evaluate(1., -40.) - expected) < 1.e-14 &&
        std::abs(ref.evaluate(.2, -10.) -
                 (expected + b.insertion_pcplus - a.insertion_pcplus)) < 1.e-14,
        "full volume response retained on charging");
  const auto tagged = OzInsertionReference::tagged(v, -40., 81., -24., 31.);
  const double adjusted_site = kt*.033*(31. + 50./(.033*50.));
  check(std::abs(tagged.site_work() - adjusted_site) < 1.e-14 &&
        tagged.molecular_work() == ref.molecular_work() &&
        std::abs(tagged.evaluate(.2, -10.) - ref.evaluate(.2, -10.) -
                 ref.site_work() + adjusted_site) < 1.e-14, "tagged site slope");
  for (double vol : {-1., 0., 31.})
    check(OzInsertionReference::tagged(v, -40., vol, -24., 31.).site_work() ==
          OzInsertionReference(v, -40., vol).site_work(), "small cavity unchanged");
  check(std::abs(OzInsertionReference::tagged(v, -40., 81.,
                  1. - 1./(.033*2.), 31.).site_work() - ref.site_work()) < 1.e-14,
        "exact tag volume leaves site work unchanged");
  check(std::abs(OzInsertionReference(v, 0., 0.).evaluate(.2, -10.) -
                 b.insertion_pcplus) < 1.e-14, "zero reference");
  check(oz_collective_insertion(v,0.,0.,0.) == 0. &&
        oz_collective_insertion(v,1.,1.,0.) == 1., "nonpositive displaced volume");
  SolvationResult toy;
  toy.converged = true;
  toy.rism_total_correlation = {-1., 0., -.25, .75};
  // First cell has mean deficit 1/2, second -1/2: signed cubes cancel.
  check(std::abs(oz_cubic_volume(v,toy,.5))<1.e-14, "signed cubic weighting");
  toy.rism_total_correlation[3] = 0.;
  check(std::abs(oz_cubic_volume(v,toy,.5)-1./64)<1.e-14, "site mean before cube");
  auto reject = [](const AmberXvvData &bulk, double moment = 0.) {
    try { (void)oz_pressure(bulk, 0., moment); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid pressure input accepted");
  };
  reject(v, std::numeric_limits<double>::quiet_NaN());
  auto bad = v;
  bad.sites_per_species = {1, 1};
  reject(bad);
  bad = v;
  bad.sites[1].bulk_density = .033;
  reject(bad);
  bad = v;
  bad.sites[1].charge = 0.;
  reject(bad);
  bad = v;
  bad.compressibility = 0.;
  reject(bad);
}
} // namespace

int main() {
  pressure_reference();
  Kokkos::ScopeGuard runtime;
  test_pse2();
  test_shifted_oz();
  test_packing_cycle();
  test_pair_map(10);
  test_pair_map(11);
  test_pair_work();
  test_wca();
  test_fragment_insertion();
  test_two_grid_field();
  test_field_derivative(12, false);
  test_field_derivative(12, true);
  test_field_derivative(13, true);
  test_moment_derivative(12, false);
  test_moment_derivative(13, true);
  test_moment_derivative(13, true, true);
  double a = test_field(16), b = test_field(31), c = test_field(48);
  check(a < 1e-6 && b < a / 10 && c < b / 4, "periodic field accuracy");
  auto q = dipole(16);
  const auto cycle = oz_periodic_two_grid_energy(q, 4);
  auto fine = dipole(32);
  const auto full = oz_periodic_kh(fine);
  check(cycle.fine_residual < 1e-10 &&
            std::abs(cycle.energy - full.energy) < 1e-10,
        "periodic fine energy");
  q.molecule.atoms[0].charge = 0;
  reject(q);
  q = dipole(16);
  q.solvent.rism_sites[0].charge = 0;
  reject(q);
  q = dipole(16);
  q.rism_grid_center.x = 9;
  reject(q);
  q = dipole(16);
  q.derivatives = DerivativeLevel::Gradient;
  reject(q);
  q = dipole(16);
  q.parallel.backend = ParallelBackend::Serial;
  reject(q);
  q = dipole(16);
  q.rism_apply_xvv_k0_correction = true;
  reject(q);
  q = dipole(16);
  q.molecule.atoms[0].charge = q.molecule.atoms[1].charge = 0;
  q.molecule.atoms[0].rism_lj_sigma = 1.5;
  q.molecule.atoms[0].rism_lj_epsilon = .01;
  q.solvent.rism_sites[0].lj_sigma = 2.;
  q.solvent.rism_sites[0].lj_epsilon = .005;
  const auto tail = oz_lj_tail(q);
  // Independent 80x80 Gauss-Legendre quadrature on each exterior face.
  check(std::abs(tail.energy + 2.5424791609265184e-5) < 1e-15 &&
            std::abs(tail.direct_moment * 8.617333262145e-5 *
                         q.solvent.temperature +
                     tail.energy) < 1e-15,
        "off-centre LJ exterior integral");
  q.grid_points *= 2;
  q.grid_spacing /= 2;
  check(oz_lj_tail(q).energy == tail.energy, "tail depends on resolution");
  q.rism_grid_center = q.molecule.atoms.front().position;
  check(std::abs(oz_lj_tail(q).energy + 2.3595313995705705e-5) < 1e-15,
        "centred LJ exterior integral");
  const auto neutral = oz_periodic_kh(q);
  check(std::abs(neutral.energy) > 1e-6 &&
            std::abs(neutral.energy - SolventKernals::evaluate(q).energy) <
                1e-12,
        "LJ changed");
}
