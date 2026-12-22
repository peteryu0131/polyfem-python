#include <polyfem/State.hpp>
#include <polyfem/io/YamlToJson.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "binding_wrapper.hpp"
#include "array_mesh_resources.hpp"

using namespace polyfem;

namespace
{

class PDEs
{
};

bool load_json(const std::string &json_file, json &out)
{
  std::ifstream file(json_file);
  if (!file.is_open())
    return false;

  file >> out;
  if (!out.contains("root_path"))
    out["root_path"] = json_file;
  return true;
}

bool load_yaml(const std::string &yaml_file, json &out)
{
  try
  {
    const io::FileSystemIO resources(std::filesystem::current_path());
    out = io::yaml_string_to_json(resources.read_string(yaml_file));
    if (!out.contains("root_path"))
      out["root_path"] = yaml_file;
  }
  catch (...)
  {
    return false;
  }
  return true;
}

void init_globals(State &state)
{
  static bool initialized = false;
  if (initialized)
    return;

  state.set_max_threads(1);
  state.init_logger(
      "",
      spdlog::level::level_enum::info,
      spdlog::level::level_enum::debug,
      false);
  initialized = true;
}

json settings_from_python(const py::object &settings)
{
  const std::string json_string = py::cast<std::string>(py::str(settings));
  return json::parse(json_string);
}

Eigen::MatrixXd solve_and_export(State &state)
{
  Eigen::MatrixXd sol;
  // Worker threads must be able to call Python expressions.
  py::gil_scoped_release release;
  state.solve(sol);
  state.variational_formulation->compute_errors(sol);
  state.variational_formulation->save_json(sol);
  state.variational_formulation->export_data(sol);
  return sol;
}

void set_settings_with_mesh(State &state,
                            const py::object &settings,
                            const Eigen::MatrixXd &vertices,
                            const Eigen::MatrixXi &cells)
{
  json args = settings_from_python(settings);
  json &geometry = args["geometry"];
  if (geometry.is_object()) geometry = json::array({geometry});
  // Select the array body before State::init injects the schema defaults.
  const py::object defaults = py::module_::import_("polyfempy.generated_api.generated_class").attr("RUNTIME_DEFAULTS");
  const bool enabled = py::cast<bool>(defaults["/geometry/*/enabled"]);
  const bool is_obstacle = py::cast<bool>(defaults["/geometry/*/is_obstacle"]);
  const auto type = py::cast<std::string>(defaults["/geometry/*/type"]);
  json *body = nullptr;
  for (auto &entry : geometry)
  {
    if (!entry.value("enabled", enabled) || entry.value("is_obstacle", is_obstacle)) continue;
    if (body != nullptr || entry.value("type", type) != "mesh")
      throw std::invalid_argument("Array input requires one enabled deformable mesh.");
    body = &entry;
  }
  if (body == nullptr) throw std::invalid_argument("Array input requires one enabled deformable mesh.");
  (*body)["mesh"] = ArrayMeshResources::mesh_path();
  const ArrayMeshResources resources(vertices, cells);
  state.init(args, resources, true);
  state.load_mesh();
}

void set_solver_log_level(State &state, int log_level)
{
  log_level = std::max(0, std::min(6, log_level));
  state.set_log_level(static_cast<spdlog::level::level_enum>(log_level));
}

py::dict solve_with_metadata(State &state, int log_level)
{
  set_solver_log_level(state, log_level);

  Eigen::MatrixXd sol = solve_and_export(state);

  py::dict meta;
  meta["from_bundle"] = true;
  meta["solution"] = "raw_backend_solution";

  py::dict bundle;
  bundle["_result_bundle"] = true;
  bundle["sol"] = sol;
  bundle["meta"] = meta;
  return bundle;
}

void run_polyfem_command(
    const std::string &json_file,
    const std::string &yaml_file,
    const int log_level,
    const bool strict_validation,
    const int max_threads,
    const std::string &output_dir)
{
  json in_args = json::object();
  const bool ok = !json_file.empty()
                      ? load_json(json_file, in_args)
                      : load_yaml(yaml_file, in_args);

  if (!ok)
  {
    const std::string target = !json_file.empty() ? json_file : yaml_file;
    throw std::runtime_error("unable to open " + target + " file");
  }

  json patch = json::object();
  patch["/output/log/level"_json_pointer] = log_level;
  patch["/solver/max_threads"_json_pointer] = max_threads;
  if (!output_dir.empty())
    patch["/output/directory"_json_pointer] = std::filesystem::absolute(output_dir);
  in_args.merge_patch(patch);

  State state;
  init_globals(state);
  state.init(in_args, strict_validation);
  state.load_mesh();
  state.set_log_level(static_cast<spdlog::level::level_enum>(
      std::max(0, std::min(6, log_level))));

  solve_and_export(state);
}

} // namespace

void define_pde_types(py::module_ &m)
{
  const auto &pdes = py::class_<PDEs>(m, "PDEs");

  const std::vector<std::string> materials = {
      "LinearElasticity",
      "HookeLinearElasticity",
      "SaintVenant",
      "NeoHookean",
      "MooneyRivlin",
      "MooneyRivlin3Param",
      "MooneyRivlin3ParamSymbolic",
      "UnconstrainedOgden",
      "IncompressibleOgden",
      "Stokes",
      "NavierStokes",
      "OperatorSplitting",
      "IncompressibleLinearElasticity",
      "Laplacian",
      "Helmholtz",
      "Bilaplacian",
      "AMIPS",
      "FixedCorotational"};

  for (const auto &material : materials)
    pdes.attr(material.c_str()) = material;

  pdes.doc() = "List of supported partial differential equations";

  m.def(
      "is_tensor",
      [](const std::string &pde) {
        return !(pde == "Laplacian" || pde == "Helmholtz" || pde == "Bilaplacian");
      },
      "returns true if the pde is tensorial",
      py::arg("pde"));
}

void define_solver(py::module_ &m)
{
  py::class_<State>(m, "Solver")
      .def(py::init<>())
      .def("set_settings_with_mesh", &set_settings_with_mesh,
           "load settings and an array mesh through the geometry loader",
           py::arg("json"), py::arg("vertices"), py::arg("connectivity"))
      .def("settings", [](const State &state) { return state.args.dump(2); },
           "get solver settings as JSON text")
      .def("set_settings", [](State &state, const py::object &settings, bool strict_validation) {
        state.init(settings_from_python(settings), strict_validation);
      }, "load solver settings from JSON text", py::arg("json"), py::arg("strict_validation") = false)
      .def("set_max_threads", &State::set_max_threads,
           "set maximum number of threads", py::arg("nthreads"))
      .def("set_log_level", &set_solver_log_level,
           "set PolyFEM log level, from 0 (all logs) to 6 (no logs)", py::arg("log_level"))
      .def("load_mesh_from_settings", [](State &state) { state.load_mesh(); },
           "load the mesh described by the current JSON settings")
      .def("set_mesh", &State::set_mesh,
           "load a mesh from vertices and connectivity",
           py::arg("vertices"), py::arg("connectivity"), py::arg("non_conforming") = false)
      .def("solve", &solve_with_metadata,
           "solve using the VarForm backend and return the raw solution bundle",
           py::arg("log_level") = 3);
}

void define_solve(py::module_ &m)
{
  m.def(
      "polyfem_command",
      &run_polyfem_command,
      "runs the PolyFEM command entry point",
      py::kw_only(),
      py::arg("json"),
      py::arg("yaml") = std::string(""),
      py::arg("log_level") = int(1),
      py::arg("strict_validation") = bool(true),
      py::arg("max_threads") = int(1),
      py::arg("output_dir") = "");
}
