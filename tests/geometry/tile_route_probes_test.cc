#include <Cellerator/geometry/packing/tile_route_probes.hh>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace cellerator::geometry::packing;
using namespace cellerator::ops::routing;

constexpr uint32_t source = 0, gateway = 1, alternate = 2, signal = 3;
constexpr uint32_t destinations[] = {gateway, alternate, source};

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

bool read_state(void*, uint32_t, uint32_t, const TileMembers&, float* state, uint32_t* observed) {
    for (unsigned i = 0; i < tile_route_width*tile_route_width; ++i) state[i] = 0;
    *observed = 0;
    return true;
}

bool read_loss(void* context, uint32_t cell, const uint32_t* visited, uint32_t opened, double* loss) {
    ++*static_cast<unsigned*>(context);
    require(opened && visited[0] == source, "branches must share their first source");
    const uint32_t final = visited[opened - 1];
    if ((cell == 1 && opened > 1 && visited[1] == alternate) || (cell == 2 && final == source))
        return false;
    *loss = final == signal ? 0 : final == gateway ? 0.5 : final == alternate ? 0.75 : 1;
    return true;
}

void check_probes() {
    TileMembers members[4]{};
    for (auto& tile : members) for (auto& gene : tile.gene) gene = no_tile_gene;
    TileMenu menus[4]{};
    menus[source].count = 2;
    menus[source].edges[0].destination = gateway;
    menus[source].edges[0].gate.bias = 2;
    menus[source].edges[1].destination = alternate;
    menus[source].edges[1].gate.bias = -1;
    menus[gateway].count = 1;
    menus[gateway].edges[0].destination = signal;
    menus[gateway].edges[0].gate.bias = -1;
    const TileModel model{members, menus, 4, 1};
    require(validate_tile_model(model) == TileRouteStatus::ok, "valid test model");

    const uint32_t prefix[] = {source};
    const uint32_t exhausted[] = {source, gateway, signal};
    const TileProbeCase cases[] = {
        {0, prefix, 1, alternate}, {1, prefix, 1, alternate},
        {2, prefix, 1, alternate}, {3, exhausted, 3, alternate}
    };
    unsigned readout_calls = 0;
    float gain[12], stop_gain[12];
    uint8_t known[12], stop_known[12];
    uint32_t forced[3], visited[3];
    TileCandidate frontier[3];
    const TileProbeWorkspace work{forced, 3, visited, 3, frontier, 3};
    const TileProbeReadout readout{&readout_calls, read_loss};
    const auto measure = [&](uint32_t budget, TileProbeBaseline baseline, size_t cases_to_measure) {
        const TileProbeOptions options{budget, 0, baseline, 0.125, 0.25};
        return measure_tile_route_gains(model, {nullptr, read_state}, cases, cases_to_measure,
            destinations, 3, options, readout, work, gain, known, 12, {stop_gain, stop_known, 12});
    };

    require(measure(2, TileProbeBaseline::continue_route, 1) == TileRouteStatus::ok,
            "measure continuing baseline at cap");
    require(known[0] && gain[0] == 0, "identical full routes cannot earn a replay discount");
    require(known[1] && gain[1] == -0.25f, "continuing baseline gain");
    require(stop_known[0] && stop_gain[0] == 0.375f, "stop gains use only continuation work");
    require(stop_known[1] && stop_gain[1] == 0.125f, "alternate gain relative to stop");
    require(!known[2] && !stop_known[2], "already visited destination is unavailable");

    require(measure(3, TileProbeBaseline::continue_route, 1) == TileRouteStatus::ok,
            "measure continuing baseline with spare capacity");
    require(known[0] && gain[0] == 0, "identical short routes cannot earn a replay discount");
    require(stop_known[0] && stop_gain[0] == 0.125f, "charge scores from the continued route");

    menus[gateway].edges[0].gate.bias = 2;
    require(measure(3, TileProbeBaseline::force, 4) == TileRouteStatus::ok, "measure forced baseline");
    // A's existing nomination lets the alternate branch open B as its last tile.
    // Opening B first has time to follow B's nomination of C.
    require(known[0] && gain[0] == 0.25f, "gateway uses its final hop under the same cap");
    require(known[1] && gain[1] == 0, "identical forced continuation has zero gain");
    require(stop_known[0] && stop_gain[0] == 0.5f, "stop-relative label retains the gateway gain");
    require(!known[3] && stop_known[3] && stop_gain[3] == stop_gain[0],
            "a missing forced alternative does not suppress a valid stop comparison");
    require(known[6] && !stop_known[6], "a missing stop does not suppress a forced comparison");
    require(!known[9] && !stop_known[9], "exhausted cap yields no labels");

    readout_calls = 0;
    require(measure(3, TileProbeBaseline::stop, 1) == TileRouteStatus::ok, "measure explicit stop");
    require(readout_calls == 3 && known[0] && gain[0] == 0.5f && gain[0] == stop_gain[0],
            "explicit stop supplies both panels with one baseline and two candidate readouts");
    require(measure_tile_route_gains(model, {nullptr, read_state}, cases, 1, destinations, 3,
            {3, 0, TileProbeBaseline::stop}, readout, work, gain, known, 12,
            {stop_gain, stop_known, 2}) == TileRouteStatus::capacity, "reject undersized stop output");
    require(known[0] && gain[0] == 0.5f, "capacity error preserves prior panel");
}

void check_exploration() {
    const uint32_t admissible[] = {0, 1, 3, 5}, proposals[] = {9, 0, 3, 3, 2, 5}, excluded[] = {0, 1};
    uint32_t a[3]{}, b[3]{};
    size_t n = 0, m = 0;
    require(explore_tile_destinations(6, admissible, 4, proposals, 6, excluded, 2, 13,
            1, 2, 0, a, 3, &n) == TileRouteStatus::ok && n == 1 && a[0] == 3,
            "zero draw budget preserves admissible proposals");
    require(explore_tile_destinations(6, admissible, 4, proposals, 6, excluded, 2, 13,
            1, 2, 20, a, 3, &n) == TileRouteStatus::ok && n == 2 && a[0] == 3 && a[1] == 5,
            "draws can find an off-menu candidate and return fewer than requested");
    require(explore_tile_destinations(6, admissible, 4, proposals, 6, excluded, 2, 13,
            1, 2, 20, b, 3, &m) == TileRouteStatus::ok && m == n && b[0] == a[0] && b[1] == a[1],
            "exploration is reproducible");
}

} // namespace

int main() {
    check_probes();
    check_exploration();
}
