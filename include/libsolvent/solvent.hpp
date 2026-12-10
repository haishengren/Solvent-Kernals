#pragma once
#include "types.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace libsolvent {

// Built-in solvent records provide reproducible SMD/continuum defaults for
// common water, alcohol, nitrile, aromatic, ketone, halogenated and polar
// aprotic solvents. Lookup is case-insensitive and ignores leading/trailing
// whitespace. Other records can be assembled directly in SolventParameters.
// Values are expressed in the same Angstrom/electron/eV convention as the CPU reference kernels.
SolventParameters solvent_parameters(const std::string& name);
std::vector<std::string> available_solvents();

// Return a reproducible molecular-site parameterization suitable for a
// standard 3D-RISM request.  These presets contain only the site charges,
// number densities and Lennard-Jones parameters; a physically matched bulk
// susceptibility must still be imported from an XVV/1D-RISM source with
// apply_amber_xvv().  Keeping the response separate prevents a site model
// from being silently paired with a response generated at another state.
// Names are case-insensitive and accept "water"/"tip3p"/"water-tip3p" and
// "spc"/"spc-water" aliases.
SolventParameters rism_solvent_parameters(const std::string& name);

// Canonical names of the built-in 3D-RISM site presets.
std::vector<std::string> available_rism_solvents();

// Build-time provenance for the generated Minnesota SMD descriptor table.
// The hash identifies the exact mnsddb.txt input used to generate this build.
std::string smd_database_source_sha256();
std::size_t smd_database_record_count();

} // namespace libsolvent
