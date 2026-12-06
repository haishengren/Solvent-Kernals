#include "libsolvent/rism_io.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>

namespace libsolvent {
namespace {
void collective_valid(bool valid,const char* message) {
  int status = valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE,&status,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  if (!status) throw std::runtime_error(message);
}

template <class T>
void broadcast(T* values,std::size_t size,MPI_Datatype type,int root) {
  constexpr std::size_t chunk = 65536;
  for (std::size_t offset = 0; offset < size;) {
    const int count = static_cast<int>(std::min(chunk,size-offset));
    MPI_Bcast(values+offset,count,type,root,MPI_COMM_WORLD);
    offset += static_cast<std::size_t>(count);
  }
}
} // namespace

AmberXvvData load_amber_xvv_mpi(const std::string& path,int root) {
  if (!mpi_runtime_initialized())
    throw std::runtime_error("collective XVV loading requires active MPI_Init");
  int rank = 0, world = 1, smallest = 0, largest = 0;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&world);
  MPI_Allreduce(&root,&smallest,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  MPI_Allreduce(&root,&largest,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if (smallest != largest || root < 0 || root >= world)
    throw std::invalid_argument("XVV MPI ranks must agree on a valid root");
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  AmberXvvData data;
  // site count, species count, radial sample count, path bytes, name bytes,
  // and the optional per-site k=0 correction arrays.
  std::array<unsigned long long,8> dimensions{};
  std::array<double,9> state{};
  std::array<char,4096> error{};
  int read_status = 1;
  if (rank == root) {
    try {
      data = load_amber_xvv(path);
      std::size_t name_bytes = 0;
      for (const auto& site : data.sites) {
        if (site.name.size() > std::string{}.max_size()-name_bytes)
          throw std::length_error("XVV site names exceed the addressable range");
        name_bytes += site.name.size();
      }
      dimensions = {data.sites.size(),data.sites_per_species.size(),data.susceptibility.sample_count,
                    data.source_path.size(),name_bytes,
                    data.background_correction.size(),data.delhv0.size(),
                    data.delhv0_dt.size()};
      state = {data.temperature,data.dielectric,data.radial_grid_spacing,data.inverse_debye_length,
               data.susceptibility.wave_number_spacing,data.compressibility,
               data.charge_smearing,data.reciprocity_max_absolute_error,
               data.reciprocity_max_relative_correction};
    } catch (const std::exception& failure) {
      read_status = 0;
      const char* message = failure.what();
      const std::size_t length = std::min(error.size()-1,std::strlen(message));
      std::copy_n(message,length,error.begin());
    } catch (...) {
      read_status = 0;
      constexpr char message[] = "unknown error reading the root XVV file";
      std::copy_n(message,sizeof(message),error.begin());
    }
  }
  MPI_Bcast(&read_status,1,MPI_INT,root,MPI_COMM_WORLD);
  if (!read_status) {
    MPI_Bcast(error.data(),static_cast<int>(error.size()),MPI_CHAR,root,MPI_COMM_WORLD);
    throw std::runtime_error(std::string("root XVV load failed: ")+error.data());
  }
  MPI_Bcast(dimensions.data(),static_cast<int>(dimensions.size()),MPI_UNSIGNED_LONG_LONG,root,MPI_COMM_WORLD);
  MPI_Bcast(state.data(),static_cast<int>(state.size()),MPI_DOUBLE,root,MPI_COMM_WORLD);
  const auto addressable = std::numeric_limits<std::size_t>::max();
  bool valid = true;
  for (auto value : dimensions) valid = valid && value <= addressable;
  collective_valid(valid,"XVV dimensions exceed a rank's size_t range");
  const std::size_t sites = dimensions[0], species = dimensions[1], samples = dimensions[2],
                    path_bytes = dimensions[3], name_bytes = dimensions[4],
                    background_count = dimensions[5], delhv0_count = dimensions[6],
                    delhv0_dt_count = dimensions[7];
  const auto real_max = std::vector<double>{}.max_size();
  const auto integer_max = std::vector<unsigned long long>{}.max_size();
  valid = sites > 0 && species > 0 && species <= sites && samples >= 2 &&
      sites <= data.sites.max_size() && sites <= data.multiplicities.max_size() &&
      species <= data.sites_per_species.max_size() && species <= integer_max && sites <= real_max/5 &&
      sites <= (integer_max-species)/2 && sites <= real_max/sites &&
      samples <= real_max/(sites*sites) && path_bytes <= data.source_path.max_size() &&
      name_bytes <= std::string{}.max_size() &&
      (background_count == 0 || background_count == sites) &&
      (delhv0_count == 0 || delhv0_count == sites) &&
      (delhv0_dt_count == 0 || delhv0_dt_count == sites) &&
      background_count <= real_max && delhv0_count <= real_max &&
      delhv0_dt_count <= real_max;
  collective_valid(valid,"XVV payload exceeds a rank's vector/string range");
  const std::size_t values = sites*sites*samples;
  std::vector<unsigned long long> integers;
  std::vector<double> fields;
  std::string names;
  valid = true;
  try {
    integers.resize(2*sites+species); fields.resize(6*sites); names.resize(name_bytes);
    data.susceptibility.values.resize(values); data.source_path.resize(path_bytes);
    data.background_correction.resize(background_count);
    data.delhv0.resize(delhv0_count);
    data.delhv0_dt.resize(delhv0_dt_count);
    if (rank == root) {
      std::size_t name_offset = 0;
      for (std::size_t i = 0; i < sites; ++i) {
        const auto& site = data.sites[i];
        integers[i] = data.multiplicities[i]; integers[sites+i] = site.name.size();
        fields[6*i] = site.charge; fields[6*i+1] = site.bulk_density;
        fields[6*i+2] = site.correlation_length; fields[6*i+3] = site.lj_sigma;
        fields[6*i+4] = site.lj_epsilon;
        fields[6*i+5] = data.species_charges[i];
        std::copy(site.name.begin(),site.name.end(),names.begin()+name_offset);
        name_offset += site.name.size();
      }
      for (std::size_t i = 0; i < species; ++i) integers[2*sites+i] = data.sites_per_species[i];
      // Optional correction vectors are broadcast separately below, so no
      // C++ vector layout is exposed to MPI.
    } else {
      data.sites.resize(sites); data.species_charges.resize(sites);
      data.multiplicities.resize(sites); data.sites_per_species.resize(species);
    }
  } catch (const std::exception&) { valid = false; }
  collective_valid(valid,"XVV broadcast allocation or root packing failed on a rank");
  // No host structures or size_t arrays are sent as raw bytes. MPI converts
  // numeric types; strings contain only file/name characters.
  broadcast(integers.data(),integers.size(),MPI_UNSIGNED_LONG_LONG,root);
  broadcast(fields.data(),fields.size(),MPI_DOUBLE,root);
  broadcast(names.data(),names.size(),MPI_CHAR,root);
  broadcast(data.source_path.data(),data.source_path.size(),MPI_CHAR,root);
  broadcast(data.susceptibility.values.data(),values,MPI_DOUBLE,root);
  broadcast(data.background_correction.data(),background_count,MPI_DOUBLE,root);
  broadcast(data.delhv0.data(),delhv0_count,MPI_DOUBLE,root);
  broadcast(data.delhv0_dt.data(),delhv0_dt_count,MPI_DOUBLE,root);
  valid = true;
  try {
    if (rank != root) {
      std::size_t offset = 0;
      for (std::size_t i = 0; i < sites; ++i) {
        if (integers[i] > addressable || integers[sites+i] > names.size()-offset)
          throw std::length_error("XVV metadata does not fit a rank's address range");
        const auto length = static_cast<std::size_t>(integers[sites+i]);
        data.sites[i] = {names.substr(offset,length),fields[6*i],fields[6*i+1],
                         fields[6*i+2],fields[6*i+3],fields[6*i+4]};
        data.species_charges[i] = fields[6*i+5];
        data.multiplicities[i] = static_cast<std::size_t>(integers[i]); offset += length;
      }
      if (offset != names.size()) throw std::invalid_argument("XVV metadata name size mismatch");
      for (std::size_t i = 0; i < species; ++i) {
        if (integers[2*sites+i] > addressable)
          throw std::length_error("XVV species count does not fit a rank's address range");
        data.sites_per_species[i] = static_cast<std::size_t>(integers[2*sites+i]);
      }
    }
    data.temperature = state[0]; data.dielectric = state[1]; data.radial_grid_spacing = state[2];
    data.inverse_debye_length = state[3]; data.susceptibility.wave_number_spacing = state[4];
    data.compressibility = state[5]; data.charge_smearing = state[6];
    data.reciprocity_max_absolute_error = state[7];
    data.reciprocity_max_relative_correction = state[8];
    data.susceptibility.sample_count = samples;
  } catch (const std::exception&) { valid = false; }
  collective_valid(valid,"XVV metadata reconstruction failed on a rank");
  return data;
}
} // namespace libsolvent
#else
namespace libsolvent {
AmberXvvData load_amber_xvv_mpi(const std::string&,int) {
  throw std::runtime_error("collective XVV loading requires an MPI-enabled build");
}
} // namespace libsolvent
#endif
