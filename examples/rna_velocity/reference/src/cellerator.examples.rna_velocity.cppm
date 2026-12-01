module;
#include <stddef.h>
#include <stdint.h>
#include <Cellerator/tensor/detail/native_views.hh>

export module cellerator.examples.rna_velocity;

export namespace cellerator::velocity {

enum class Code : uint8_t { ok, argument, shape, dtype, layout, capacity, overflow, nonfinite, bounds, unfinished };
struct Status {
    Code code = Code::ok;
    size_t location = 0, required = 0;
    explicit operator bool() const noexcept { return code == Code::ok; }
};
}

namespace cellerator::velocity::detail {
struct MatrixStorage {
    cellerator::tensor::detail::DenseBytes<const unsigned char> dense{};
    cellerator::tensor::detail::SparseBytes<const unsigned char> sparse{};
    cellerator::tensor::detail::DType dtype{}, index_type{}, offset_type{};
    cellerator::tensor::detail::Layout layout = cellerator::tensor::detail::Layout::invalid;
    Code code = Code::argument;
};
}

export namespace cellerator::velocity::precision {
enum class OriginalType : uint8_t { float32, float64, invalid };

// The caller keeps both columns live through the replacement call.
struct OriginalColumn {
    const void* spliced = nullptr;
    const void* unspliced = nullptr;
    ptrdiff_t spliced_stride_bytes = 0, unspliced_stride_bytes = 0;
    OriginalType spliced_type = OriginalType::float32, unspliced_type = OriginalType::float32;
    size_t rows = 0;
};

// Strides count elements. Invalid extent or precision is rejected by promotion.
template<class S, class U>
OriginalColumn original_column(const S* spliced, ptrdiff_t ss, const U* unspliced,
                               ptrdiff_t us, size_t rows) noexcept {
    ptrdiff_t sb, ub;
    if (__builtin_mul_overflow(ss, ptrdiff_t(sizeof(S)), &sb) ||
        __builtin_mul_overflow(us, ptrdiff_t(sizeof(U)), &ub))
        return {nullptr, nullptr, 0, 0, OriginalType::invalid, OriginalType::invalid, rows};
    const auto st = __is_same(S, float) ? OriginalType::float32 :
                    __is_same(S, double) ? OriginalType::float64 : OriginalType::invalid;
    const auto ut = __is_same(U, float) ? OriginalType::float32 :
                    __is_same(U, double) ? OriginalType::float64 : OriginalType::invalid;
    return {spliced, unspliced, sb, ub, st, ut, rows};
}
}

export namespace cellerator::velocity {
enum class ComputePrecision : uint8_t { float32, float64, automatic };
enum class FitStatus : uint8_t { ok, insufficient_data, no_signal, singular, constant_response };
enum class LowSignal { keep_filters, scvelo_percentile };
enum class Trimming { none, upper, tails };
struct FitOptions {
    Trimming trimming = Trimming::tails;
    double percentile_low = 5, percentile_high = 95;
    bool fit_intercept = false, positive_intercept = true, r2_adjusted = false;
    double ratio_min = -__builtin_huge_val(), ratio_max = __builtin_huge_val();
    double min_r2 = .01, min_ratio = .01;
    LowSignal low_signal = LowSignal::keep_filters;
};
struct StochasticOptions {
    FitOptions initialization;
    bool fit_second_intercept = false, refit_all_if_none = false;
};
struct RunOptions { size_t workspace_bytes = 64*1024*1024, block_genes = 64; bool unspliced_second = false; };
using StochasticRunOptions = RunOptions;

// Keep the host buffers alive and their structure fixed through execution.
// The binding copies the descriptor and borrows the values and index arrays.
struct AcquiredMatrix {
private:
    detail::MatrixStorage storage{};
    friend const detail::MatrixStorage& matrix_storage(const AcquiredMatrix& matrix) noexcept {
        return matrix.storage;
    }
    template<class T, class Stride>
    friend AcquiredMatrix borrow_matrix(cellerator::memory::const_matrix_view<T, Stride>) noexcept;
    template<class I, class T, class O>
    friend AcquiredMatrix borrow_matrix(cellerator::tensor::base::CompressedView<I, T, O>) noexcept;
    template<class T, class Stride>
    friend AcquiredMatrix borrow_binary16(cellerator::memory::const_matrix_view<T, Stride>) noexcept;
    template<class I, class T, class O>
    friend AcquiredMatrix borrow_binary16(cellerator::tensor::base::CompressedView<I, T, O>) noexcept;
};

template<class T, class Stride>
AcquiredMatrix borrow_matrix(cellerator::memory::const_matrix_view<T, Stride> view) noexcept {
    namespace native = cellerator::tensor::detail;
    AcquiredMatrix matrix;
    auto& a = matrix.storage;
    a.layout = native::Layout::dense;
    a.dtype = native::dtype<T>();
    a.dense = native::erase(view);
    a.code = view.where.kind == cellerator::memory::domain::device ? Code::argument :
             a.dense.rank() != 2 ? Code::overflow : Code::ok;
    return matrix;
}

template<class T, class Stride>
AcquiredMatrix borrow_matrix(cellerator::memory::matrix_view<T, Stride> view) noexcept {
    return borrow_matrix(cellerator::memory::as_const(view));
}

template<class I, class T, class O>
AcquiredMatrix borrow_matrix(cellerator::tensor::base::CompressedView<I, T, O> view) noexcept {
    namespace native = cellerator::tensor::detail;
    AcquiredMatrix matrix;
    auto& a = matrix.storage;
    a.layout = native::layout(view);
    a.dtype = native::dtype<T>();
    a.index_type = native::dtype<I>();
    a.offset_type = native::dtype<O>();
    a.sparse = native::erase(
        cellerator::tensor::base::CompressedView<I, const T, O>{view.structure, view.values});
    a.code = a.layout == native::Layout::invalid ? Code::layout :
             !a.sparse.value_size() ? Code::overflow : Code::ok;
    return matrix;
}

// The entire value representation is a native-endian IEEE binary16 word.
// A uint16_t view can hold these words. Borrowing leaves the value bytes intact.
template<class T, class Stride>
AcquiredMatrix borrow_binary16(cellerator::memory::const_matrix_view<T, Stride> view) noexcept {
    static_assert(sizeof(T) == sizeof(uint16_t) && __is_trivially_copyable(T));
    AcquiredMatrix matrix = borrow_matrix(view);
    matrix.storage.dtype = cellerator::tensor::detail::DType::float16;
    return matrix;
}

template<class T, class Stride>
AcquiredMatrix borrow_binary16(cellerator::memory::matrix_view<T, Stride> view) noexcept {
    return borrow_binary16(cellerator::memory::as_const(view));
}

template<class I, class T, class O>
AcquiredMatrix borrow_binary16(cellerator::tensor::base::CompressedView<I, T, O> view) noexcept {
    static_assert(sizeof(T) == sizeof(uint16_t) && __is_trivially_copyable(T));
    AcquiredMatrix matrix = borrow_matrix(view);
    matrix.storage.dtype = cellerator::tensor::detail::DType::float16;
    return matrix;
}

// Masks/selection are borrowed; null genes means all source genes.
// A nonnull empty selection is valid.
struct Input {
    AcquiredMatrix spliced, unspliced, weights;
    const size_t* genes = nullptr;
    size_t gene_count = 0;
    const uint8_t* fit_mask = nullptr;
    const uint8_t* gene_mask = nullptr;
    ptrdiff_t fit_mask_stride = 1, gene_mask_stride = 1;
};
}

namespace cellerator::velocity::detail {
inline bool has_binary16(const Input& input) noexcept {
    constexpr auto half = cellerator::tensor::detail::DType::float16;
    return matrix_storage(input.spliced).dtype == half || matrix_storage(input.unspliced).dtype == half ||
           matrix_storage(input.weights).dtype == half;
}
}

export namespace cellerator::velocity {
struct Entry { size_t index = 0, position = 0; };
struct ColumnIndex { size_t* offsets = nullptr; Entry* entries = nullptr; };
struct GraphIndex { size_t* rows = nullptr; size_t* columns = nullptr; Entry* row_edges = nullptr; Entry* column_edges = nullptr; size_t edges = 0; };
struct PreparationSize { size_t indices = 0, entries = 0; };
struct PreparationBuffers {
    size_t* indices = nullptr; size_t index_capacity = 0;
    Entry* entries = nullptr; size_t entry_capacity = 0;
};
struct PreparedInput {
    Input input;
    size_t rows = 0, columns = 0, genes = 0;
    ColumnIndex spliced, unspliced;
    GraphIndex graph;
};
Status validate(const Input&);
Status preparation_size(const Input&, PreparationSize&);
Status prepare(const Input&, const PreparationBuffers&, PreparedInput&);
// Trusted preparation omits scans for values/ranges, but still reports capacity.
Status prepare_unchecked(const Input&, const PreparationBuffers&, PreparedInput&);

struct WorkspaceSize { size_t scalars = 0, masks = 0, block = 0, bytes = 0; };
template<class T> struct Workspace {
    T* ms = nullptr; T* mu = nullptr; T* score = nullptr;
    T* mss = nullptr; T* mus = nullptr; T* muu = nullptr;
    T* source_s = nullptr; T* source_u = nullptr;
    uint8_t* mask = nullptr;
    size_t rows = 0, block = 0, scratch_bytes = 0;
    bool stochastic = false;
};
using Workspace64 = Workspace<double>;
using Workspace32 = Workspace<float>;
template<class T> Status workspace_size(const PreparedInput&, RunOptions, bool stochastic, WorkspaceSize&);
template<class T> Status bind_workspace(const PreparedInput&, RunOptions, bool stochastic,
    T* storage, size_t scalar_capacity, uint8_t* mask, size_t mask_capacity, Workspace<T>&);

template<class T> struct BasicGeneFit { T gamma = 0, offset = 0, r2 = 0; FitStatus status = FitStatus::insufficient_data; bool selected = false; };
using GeneFit = BasicGeneFit<double>;
using GeneFit32 = BasicGeneFit<float>;
// Result arrays are pairwise disjoint and disjoint from input, topology,
// workspace and numerical outputs. Binding checks capacities, not provenance.
template<class T> struct BasicFitResult {
    T* gamma = nullptr; T* offset = nullptr; T* r2 = nullptr;
    bool* genes = nullptr; uint8_t* status = nullptr;
    size_t capacity = 0;
    bool low_signal = false;
};
using FitResult = BasicFitResult<double>;
using FitResult32 = BasicFitResult<float>;
template<class T> struct BasicMomentBlock {
    size_t first = 0, count = 0, rows = 0;
    ptrdiff_t stride = 0;
    T* spliced = nullptr; T* unspliced = nullptr;
};
using MomentBlock = BasicMomentBlock<double>;
using MomentBlock32 = BasicMomentBlock<float>;
template<class T> struct BasicFitBlock {
    size_t first = 0, count = 0;
    T* gamma = nullptr; T* offset = nullptr; T* r2 = nullptr;
    bool* selected = nullptr; uint8_t* status = nullptr;
};
using FitBlock = BasicFitBlock<double>;
using FitBlock32 = BasicFitBlock<float>;
template<class T> struct BasicBlockSink { void* context = nullptr; void (*write)(void*, const BasicMomentBlock<T>&, const BasicFitBlock<T>&) = nullptr; };
using BlockSink = BasicBlockSink<double>;
using BlockSink32 = BasicBlockSink<float>;
// Positions in prepared gene order, including repeated source genes.
struct GeneRange { size_t first = 0, count = 0; };

template<class T> struct BasicReferenceStages {
    const PreparedInput* input = nullptr;
    Workspace<T>* workspace = nullptr;
    FitOptions options;
    BasicFitResult<T> result;
    BasicBlockSink<T> sink;
    size_t next = 0;
    bool finished = false;
    BasicMomentBlock<T> moments(size_t first, size_t count);
    BasicFitBlock<T> fit(BasicMomentBlock<T>);
    void emit(BasicMomentBlock<T>, BasicFitBlock<T>);
    Status process_block(GeneRange);
    BasicFitResult<T> finish();
};
using ReferenceStages = BasicReferenceStages<double>;
using ReferenceStages32 = BasicReferenceStages<float>;
template<class T> Status bind_stages(const PreparedInput&, Workspace<T>&, FitOptions,
    BasicFitResult<T>, BasicReferenceStages<T>&, BasicBlockSink<T> = {});
// Bind distinct worker scratch and share the coordinator's result arrays.
// Cover every position once with disjoint ranges and join before finish on the
// coordinator. Each sink consumes its borrowed blocks during the call.
template<class T> Status bind_worker(const BasicReferenceStages<T>&, Workspace<T>&,
    BasicReferenceStages<T>&, BasicBlockSink<T> = {});

struct RuntimeOperations;
// Whole-region replacement precedes reference scheduling. Concrete intermediates
// and results belong to Operations; the reference's host layout is optional.
// Trusted schedule precondition: block > 0 unless Operations::run bypasses it.
template<class Operations> requires (!__is_same(Operations,RuntimeOperations) && !__is_same(Operations,const RuntimeOperations))
auto steady_state_with(Operations& o, size_t genes, size_t block = 64) {
    if constexpr (requires { o.run(); }) return o.run();
    else {
        if constexpr (requires { o.begin(); }) o.begin();
        for (size_t first = 0; first < genes;) {
            size_t count = genes-first < block ? genes-first : block;
            if constexpr (requires { o.process_block(first,count); }) o.process_block(first,count);
            else { auto m=o.moments(first,count); auto f=o.fit(m); o.emit(m,f); }
            first += count;
        }
        return o.finish();
    }
}
// Preconditions: block > 0; callbacks used by the selected region are nonnull.
// State/results remain entirely caller-owned, including novel device layouts.
struct RuntimeOperations {
    void* context = nullptr;
    Status (*run)(void*) = nullptr;
    Status (*begin)(void*) = nullptr;
    Status (*initialize)(void*) = nullptr;
    Status (*initial_block)(void*,size_t,size_t) = nullptr;
    Status (*resolve)(void*) = nullptr;
    Status (*moments)(void*,size_t,size_t) = nullptr;
    Status (*scales)(void*,size_t,size_t) = nullptr;
    Status (*fit)(void*,size_t,size_t) = nullptr;
    Status (*emit)(void*,size_t,size_t) = nullptr;
    Status (*process_block)(void*,size_t,size_t) = nullptr;
    Status (*finish)(void*) = nullptr;
};
Status steady_state_with(const RuntimeOperations&, size_t genes, size_t block = 64);

enum class StochasticStatus : uint8_t { ok, not_selected, invalid_initialization, insufficient_data, zero_scale, singular, nonfinite };
template<class T> struct BasicStochasticScales { T first = 0, second = 0; StochasticStatus status = StochasticStatus::not_selected; };
using StochasticScales = BasicStochasticScales<double>;
using StochasticScales32 = BasicStochasticScales<float>;
template<class T> struct BasicStochasticGeneFit {
    T gamma = 0, offset = 0, offset2 = 0;
    BasicStochasticScales<T> scales;
    StochasticStatus status = StochasticStatus::not_selected;
    T objective = 0;
};
using StochasticGeneFit = BasicStochasticGeneFit<double>;
using StochasticGeneFit32 = BasicStochasticGeneFit<float>;
template<class T> struct BasicStochasticFitResult {
    BasicFitResult<T> initialization;
    T* gamma = nullptr; T* offset = nullptr; T* offset2 = nullptr;
    T* first_scale = nullptr; T* second_scale = nullptr; T* objective = nullptr;
    uint8_t* status = nullptr;
    size_t capacity = 0;
    bool refit_all = false;
};
using StochasticFitResult = BasicStochasticFitResult<double>;
using StochasticFitResult32 = BasicStochasticFitResult<float>;
template<class T> struct BasicStochasticMomentBlock {
    size_t first = 0, count = 0, rows = 0;
    ptrdiff_t stride = 0;
    T* spliced = nullptr; T* unspliced = nullptr; T* spliced_second = nullptr;
    T* cross = nullptr; T* unspliced_second = nullptr;
};
using StochasticMomentBlock = BasicStochasticMomentBlock<double>;
using StochasticMomentBlock32 = BasicStochasticMomentBlock<float>;
template<class T> struct BasicStochasticScaleBlock { size_t first=0,count=0; T* first_scale=nullptr; T* second_scale=nullptr; uint8_t* status=nullptr; };
template<class T> struct BasicStochasticFitBlock {
    size_t first=0,count=0;
    T* gamma=nullptr; T* offset=nullptr; T* offset2=nullptr;
    T* first_scale=nullptr; T* second_scale=nullptr; uint8_t* status=nullptr; T* objective=nullptr;
};
using StochasticScaleBlock=BasicStochasticScaleBlock<double>;
using StochasticScaleBlock32=BasicStochasticScaleBlock<float>;
using StochasticFitBlock=BasicStochasticFitBlock<double>;
using StochasticFitBlock32=BasicStochasticFitBlock<float>;
template<class T> struct BasicStochasticBlockSink { void* context=nullptr; void (*write)(void*,const BasicStochasticMomentBlock<T>&,const BasicStochasticFitBlock<T>&)=nullptr; };
using StochasticBlockSink=BasicStochasticBlockSink<double>;
template<class T> struct BasicStochasticReferenceStages {
    const PreparedInput* input=nullptr;
    Workspace<T>* workspace=nullptr;
    StochasticOptions options;
    BasicStochasticFitResult<T> result;
    BasicStochasticBlockSink<T> sink;
    size_t next=0;
    bool resolved=false,finished=false;
    BasicMomentBlock<T> initial_moments(size_t,size_t);
    BasicFitBlock<T> initial_fit(BasicMomentBlock<T>);
    void accept_initialization(BasicMomentBlock<T>,BasicFitBlock<T>);
    Status initialize_block(GeneRange);
    void resolve_selection();
    BasicStochasticMomentBlock<T> moments(size_t,size_t);
    BasicStochasticScaleBlock<T> scales(BasicStochasticMomentBlock<T>);
    BasicStochasticFitBlock<T> fit(BasicStochasticMomentBlock<T>,BasicStochasticScaleBlock<T>);
    void emit(BasicStochasticMomentBlock<T>,BasicStochasticFitBlock<T>);
    Status process_block(GeneRange);
    BasicStochasticFitResult<T> finish();
};
using StochasticReferenceStages=BasicStochasticReferenceStages<double>;
using StochasticReferenceStages32=BasicStochasticReferenceStages<float>;
template<class T> Status bind_stages(const PreparedInput&,Workspace<T>&,StochasticOptions,
    BasicStochasticFitResult<T>,BasicStochasticReferenceStages<T>&,BasicStochasticBlockSink<T> = {});
// After the initialization workers join, resolve selection on the coordinator
// once and rebind each worker before the refinement blocks.
template<class T> Status bind_worker(const BasicStochasticReferenceStages<T>&, Workspace<T>&,
    BasicStochasticReferenceStages<T>&, BasicStochasticBlockSink<T> = {});
// Trusted schedule precondition: block > 0 unless Operations::run bypasses it.
template<class Operations> requires (!__is_same(Operations,RuntimeOperations) && !__is_same(Operations,const RuntimeOperations))
auto stochastic_with(Operations& o,size_t genes,size_t block=64) {
    if constexpr (requires { o.run(); }) return o.run();
    else {
        if constexpr (requires { o.begin(); }) o.begin();
        if constexpr (requires { o.initialize(); }) o.initialize();
        else {
            for (size_t first=0;first<genes;) { size_t count=genes-first<block?genes-first:block;
                auto m=o.initial_moments(first,count);auto f=o.initial_fit(m);o.accept_initialization(m,f);first+=count; }
            o.resolve_selection();
        }
        for(size_t first=0;first<genes;) {size_t count=genes-first<block?genes-first:block;
            if constexpr(requires{o.process_block(first,count);})o.process_block(first,count);
            else {auto m=o.moments(first,count);auto s=o.scales(m);auto f=o.fit(m,s);o.emit(m,f);}first+=count;}
        return o.finish();
    }
}
Status stochastic_with(const RuntimeOperations&,size_t genes,size_t block=64);

namespace reference {
Status validate(const FitOptions&);
Status validate(const StochasticOptions&);
// Raw per-gene routines are trusted: signed strides, score_scratch[rows],
// masks[rows], nonoverlap, finite options and enabled inputs are caller contracts.
GeneFit fit_gene(const double*,const double*,size_t,ptrdiff_t,const FitOptions&,double*,const uint8_t* = nullptr,bool = true);
GeneFit32 fit_gene(const float*,const float*,size_t,ptrdiff_t,const FitOptions&,float*,const uint8_t* = nullptr,bool = true);
StochasticScales stochastic_scales(const double*,const double*,const double*,const double*,size_t,ptrdiff_t,const GeneFit&,const StochasticOptions&,double*,const uint8_t* = nullptr);
StochasticScales32 stochastic_scales(const float*,const float*,const float*,const float*,size_t,ptrdiff_t,const GeneFit32&,const StochasticOptions&,float*,const uint8_t* = nullptr);
StochasticGeneFit stochastic_fit_gene(const double*,const double*,const double*,const double*,size_t,ptrdiff_t,const GeneFit&,StochasticScales,const StochasticOptions&,double*,const uint8_t* = nullptr);
StochasticGeneFit32 stochastic_fit_gene(const float*,const float*,const float*,const float*,size_t,ptrdiff_t,const GeneFit32&,StochasticScales32,const StochasticOptions&,float*,const uint8_t* = nullptr);
// Use float computation buffers for any binary16 operand.
template<class T> void moments(const PreparedInput&,size_t,size_t,T*,T*);
template<class T> void second_moments(const PreparedInput&,size_t,size_t,T*,T*,T*,T*,T*,T*,T*);
template<class T> void moments_from(const PreparedInput&,const PreparedInput&,size_t,size_t,T*,T*);
template<class T> void moments_from(const PreparedInput&,const precision::OriginalColumn&,T*,T*,size_t);
template<class T> void second_moments_from(const PreparedInput&,const precision::OriginalColumn&,T*,T*,T*,T*,T*,size_t);
template<class T,class O> void residuals(const BasicMomentBlock<T>&,const BasicFitBlock<T>&,O*,ptrdiff_t,ptrdiff_t=1);
template<class T,class O> void stochastic_residuals(const BasicStochasticMomentBlock<T>&,const BasicStochasticFitBlock<T>&,O*,O*,ptrdiff_t,ptrdiff_t=1);
template<class T> Status steady_state(const PreparedInput&,Workspace<T>&,BasicFitResult<T>&,FitOptions = {},BasicBlockSink<T> = {});
// Output capacities are element spans including signed-stride gaps. The pointer
// addresses logical row zero. Output regions are disjoint from all other buffers.
template<class T,class O> Status steady_state_into(const PreparedInput&,Workspace<T>&,BasicFitResult<T>&,O*,size_t,ptrdiff_t,FitOptions = {});
template<class T> Status stochastic(const PreparedInput&,Workspace<T>&,BasicStochasticFitResult<T>&,StochasticOptions = {},BasicStochasticBlockSink<T> = {});
template<class T,class O> Status stochastic_into(const PreparedInput&,Workspace<T>&,BasicStochasticFitResult<T>&,O*,size_t,O*,size_t,ptrdiff_t,StochasticOptions = {});
struct NeighborhoodSize { size_t entries=0, indices=0, scratch_entries=0; };
struct NeighborhoodBuffers { size_t* indices=nullptr;size_t index_capacity=0;Entry* scratch=nullptr;size_t scratch_capacity=0;float* values=nullptr;size_t* columns=nullptr;size_t* offsets=nullptr;size_t capacity=0,offset_capacity=0; };
Status neighborhood_size(const AcquiredMatrix&,NeighborhoodSize&);
Status prepare_neighborhood(const AcquiredMatrix&,const NeighborhoodBuffers&,size_t& used);
}
namespace cpu {
template<class T> Status steady_state(const PreparedInput&,Workspace<T>&,BasicFitResult<T>&,FitOptions = {},BasicBlockSink<T> = {});
template<class T> Status stochastic(const PreparedInput&,Workspace<T>&,BasicStochasticFitResult<T>&,StochasticOptions = {},BasicStochasticBlockSink<T> = {});
}
}

export namespace cellerator::velocity::precision {

struct SensitivityOptions { double band = .5, prediction_limit = .1, r2_limit = .05; };
enum class SensitivityState : uint8_t { no_trimming, unscoreable, stable, sensitive };
template<class T> struct BasicSensitivityReport {
    SensitivityState state = SensitivityState::unscoreable;
    T low = 0, high = 0, delta = 0, prediction_change = 0, r2_change = 0;
    FitStatus expanded_status = FitStatus::insufficient_data;
    FitStatus contracted_status = FitStatus::insufficient_data;
    bool status_change = false, selection_change = false;
};
using SensitivityReport = BasicSensitivityReport<double>;
using SensitivityReport32 = BasicSensitivityReport<float>;

enum class PrecisionCode : uint8_t { ok, invalid_argument, insufficient_capacity, unavailable, replacement_failed };
struct PrecisionCheck { PrecisionCode code = PrecisionCode::ok; size_t location = 0, required = 0; };

// scratch holds at least rows elements when trimming is enabled; the buffers
// are disjoint and have a common signed element stride. The unchecked routines
// require valid options, extents and pointers. The report is advisory only.
PrecisionCheck validate_sensitivity(size_t rows, ptrdiff_t stride, const void* spliced,
    const void* unspliced, const void* scratch, size_t scratch_count,
    const FitOptions&, SensitivityOptions = {}) noexcept;
SensitivityReport sensitivity_gene(const double* spliced, const double* unspliced,
    size_t rows, ptrdiff_t stride, const GeneFit& baseline, const FitOptions&,
    double* scratch, const uint8_t* fit_mask = nullptr, bool gene_enabled = true,
    SensitivityOptions = {}) noexcept;
SensitivityReport32 sensitivity_gene(const float* spliced, const float* unspliced,
    size_t rows, ptrdiff_t stride, const GeneFit32& baseline, const FitOptions&,
    float* scratch, const uint8_t* fit_mask = nullptr, bool gene_enabled = true,
    SensitivityOptions = {}) noexcept;

struct OriginalSource {
    void* context = nullptr;
    bool (*acquire)(void*, size_t source_gene, OriginalColumn&) = nullptr;
};
enum class PromotionStatus : uint8_t { not_requested, promoted, unavailable };

// A replacement callback consumes the original column immediately. position
// is the prepared-gene index, offset is its position within the active block;
// second is false for initial moments and true for second-order moments.
struct MomentReplacement {
    void* context = nullptr;
    PrecisionCode (*replace)(void*, size_t position, size_t offset,
                             const OriginalColumn&, bool second) = nullptr;
};

// Reference replacement binds the active reference blocks and graph. Rebind
// initial/second before each corresponding block. All objects and storage are
// caller owned; output block stride is in elements and must be positive.
template<class T> struct ReferenceMoments {
    const PreparedInput* input = nullptr;
    BasicMomentBlock<T>* initial = nullptr;
    BasicStochasticMomentBlock<T>* second = nullptr;
};
PrecisionCode replace_reference64(void*, size_t position, size_t offset,
                                  const OriginalColumn&, bool second) noexcept;
PrecisionCode replace_reference32(void*, size_t position, size_t offset,
                                  const OriginalColumn&, bool second) noexcept;

// All pointers are borrowed. genes maps prepared to source order; null means
// identity. mask is in source order. status is in prepared order. Keep genes
// and mask immutable until all passes finish. A successful initial promotion
// is fetched again during the second pass. Callback changes
// and state reuse must be synchronized by the caller. Initialize before these
// trusted block calls; cover each prepared gene once per pass. On failure,
// locations before the reported position are complete; the failing callback
// may have written partial results. There is no implicit rollback.
struct Promotion {
    const size_t* genes = nullptr;
    size_t gene_count = 0, source_gene_count = 0, rows = 0;
    const uint8_t* mask = nullptr;
    size_t mask_count = 0;
    uint8_t* status = nullptr;
    size_t status_capacity = 0, promoted = 0;
    OriginalSource source;
    MomentReplacement replacement;
};
PrecisionCheck validate_promotion(const Promotion&) noexcept;
PrecisionCheck initialize_promotion(Promotion&) noexcept;
PrecisionCheck promote_initial(Promotion&, size_t first, size_t count);
PrecisionCheck promote_second(Promotion&, size_t first, size_t count);

} // namespace cellerator::velocity::precision
