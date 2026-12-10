"""Instrument a temporary expansion of the free kernel and its trace header."""
from contextlib import contextmanager
import re

import numpy as np
from unittest.mock import patch

from chatcarlo.gpu import free
from chatcarlo.gpu.free.observe import observe_text, replace_one

TRACE_WIDTH = 12
SOURCE_TEXT = free.source_text


def trace_header(text):
    text = replace_one(text, 'free_trace_width=10,', 'free_trace_width=12,')
    text = replace_one(text, 'int event, output;', 'int event, output, from, to;')
    anchor = 'for (int k=0;k<7;++k) row[k+3]=a[k];'
    text = replace_one(text, anchor, anchor+'\n    row[10]=row[11]=-1;')
    return replace_one(text, 'if (row) free_trace_write(row,event,(output>=0?stack[output]:*state).a,rng.calls);',
                       'if (row) { free_trace_write(row,event,(output>=0?stack[output]:*state).a,rng.calls); row[10]=from; row[11]=to; }')


def observe_kernel(text, *, slab):
    text = observe_text(text, slab=slab)
    for phase in ('p', 'c', 'e'):
        prefix = 'p8g2' if slab else 'free'
        start = text.index(f'P5_FN void {prefix}_{phase}(')
        end = text.find('P5_FN void ', start+1)
        end = len(text) if end < 0 else end
        body = replace_one(text[start:end], 'q->trace,&state,stack,*s,0,-1,-1}',
                           'q->trace,&state,stack,*s,0,-1,-1,-1,-1}')
        if not slab and phase == 'p':
            body = replace_one(body, 'free_record(q->trace,FREE_TRACE_PHOTON_CROSS,a,s->calls);', '''
                double *record=free_trace_slot(q->trace);
                if(record) {
                    free_trace_write(record,FREE_TRACE_PHOTON_CROSS,a,s->calls);
                    record[10]=free_material(g->scene,old);
                    record[11]=free_material(g->scene,hit.next);
                }''')
            for kind in ('FREE_TRACE_PHOTON+process', 'FREE_TRACE_PHOTON_CUT'):
                anchor = f'observation.begin({kind});'
                body = replace_one(body, anchor, anchor+'observation.from=observation.to=mid;')
            anchor = 'observation.begin(FREE_TRACE_PHOTON_ESCAPE);'
            body = replace_one(body, anchor, anchor+'observation.from=mid;')
        if not slab and phase == 'c':
            anchor = 'observation.begin(FREE_TRACE_CHARGED+event);'
            body = replace_one(body, anchor, anchor+'observation.from=observation.to=mid;')
            anchor = 'observation.begin(FREE_TRACE_CHARGED_CUT);'
            body = replace_one(body, anchor, anchor+'observation.from=observation.to=free_material(g->scene,region);')
            body = replace_one(body, 'if(event==0) return;', '''
            if(event==0) {
                observation.to=free_material(g->scene,int(a[16]));
                return;
            }''')
        text = text[:start]+body+text[end:]
    return text


def expanded(entry, observe=False):
    if not observe:
        return SOURCE_TEXT(entry)

    def expand(path, active=()):
        if path in active:
            return ''
        text = path.read_text()
        if path == free.HERE.parent/'t2_kernel.h':
            text = text.split('#else\n', 1)[1].rsplit('\n#endif // T2_SEED', 1)[0]
            text = observe_kernel(text, slab=True)
        elif path == free.HERE/'kernel.h':
            text = observe_kernel(text, slab=False)
        elif path == free.HERE/'trace.h':
            text = trace_header(text)
        return re.sub(r'^#include "([^"]+)"$', lambda m: expand((path.parent/m[1]).resolve(), (*active, path)),
                      text, flags=re.MULTILINE)

    return expand(free.HERE/entry)


@contextmanager
def instrumented():
    # Keep the same native calling convention and public engine constructors.
    with patch.object(free, 'source_text', expanded), patch.object(free, 'TRACE_WIDTH', TRACE_WIDTH):
        yield


def rows(out, history):
    used = out['counts'][history, 1]
    return out['trace'][history][:min(used, free.TRACE_CAPACITY)]


def crossings(trace, event, old, new):
    return trace[(trace[:, 0] == event) & (trace[:, 10] == old) & (trace[:, 11] == new)
                 & (trace[:, 10] >= 0) & (trace[:, 11] >= 0) & (trace[:, 10] != trace[:, 11])]


class CompactTraceTransfer:
    """Retain only initialized trace rows on transfer from the CUDA wrapper."""

    def __init__(self, cp):
        self.cp = cp
        self.used = None

    def __getattr__(self, name):
        return getattr(self.cp, name)

    def asnumpy(self, array):
        if array.ndim == 3 and array.shape[1:] == (free.TRACE_CAPACITY, TRACE_WIDTH):
            if self.used is None or len(self.used) != len(array):
                raise ValueError('CUDA trace counts must be transferred first')
            offsets = np.r_[0, self.used.cumsum()]
            history = np.repeat(np.arange(len(array)), self.used)
            event = np.arange(offsets[-1])-np.repeat(offsets[:-1], self.used)
            compact = self.cp.asnumpy(array[self.cp.asarray(history), self.cp.asarray(event)])
            return np.split(compact, offsets[1:-1])
        result = self.cp.asnumpy(array)
        if result.ndim == 2 and result.shape[1] == 5 and result.dtype == np.int64:
            self.used = np.clip(result[:, 1], 0, free.TRACE_CAPACITY)
        return result
