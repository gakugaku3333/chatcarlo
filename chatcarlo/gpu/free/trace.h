#ifndef CHATCARLO_FREE_TRACE_H
#define CHATCARLO_FREE_TRACE_H

enum {
    FREE_TRACE_PHOTON = 10, // Plus the frozen interaction number
    FREE_TRACE_PHOTON_CROSS = 15, FREE_TRACE_PHOTON_ESCAPE, FREE_TRACE_PHOTON_CUT,
    FREE_TRACE_CHARGED = 20, // Plus the frozen step event number
    FREE_TRACE_CHARGED_CUT = 27, FREE_TRACE_CHARGED_ESCAPE,
    FREE_TRACE_SECONDARY = 30, FREE_TRACE_ANNIHILATION_REST
};
constexpr int free_trace_width=10, free_trace_capacity=20000;
struct FreeTrace { double *rows; int used; };

P5_FN double *free_trace_slot(FreeTrace *trace) {
    if (!trace) return 0;
    int i=trace->used++;
    return trace->rows && i<free_trace_capacity ? trace->rows+i*free_trace_width : 0;
}

P5_FN void free_trace_write(double *row, int event, const double *a, uint64_t calls) {
    if (!row) return;
    row[0]=event;
    row[1]=double(calls);
    row[2]=a[19];
    for (int k=0;k<7;++k) row[k+3]=a[k];
}

P5_FN void free_record(FreeTrace *trace, int event, const double *a, uint64_t calls) {
    free_trace_write(free_trace_slot(trace),event,a,calls);
}

// Reserve the event before its secondary pushes. On phase exit the event
// records the resulting state. Each push records the RNG count immediately.
#ifdef P5_GPU
#define FREE_TRACE_METHOD __device__
#else
#define FREE_TRACE_METHOD
#endif
struct FreeObservation {
    FreeTrace *trace;
    const P5State *state, *stack;
    const RngState &rng;
    double *row;
    int event, output;

    FREE_TRACE_METHOD void begin(int kind) {
        event=kind;
        row=free_trace_slot(trace);
    }

    FREE_TRACE_METHOD void secondary(int index) const {
        free_record(trace,FREE_TRACE_SECONDARY,stack[index].a,rng.calls);
    }

    FREE_TRACE_METHOD ~FreeObservation() {
        if (row) free_trace_write(row,event,(output>=0?stack[output]:*state).a,rng.calls);
    }
};
#undef FREE_TRACE_METHOD
#endif
