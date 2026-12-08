"""Exact-once instrumentation of the temporary D1 kernel copies."""


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one instrumentation anchor: {old!r}")
    return text.replace(old, new)


def observe_text(text, slab=False):
    if slab:
        text = replace_one(text, '#include "physics_set.h"',
                           '#include "physics_set.h"\n#include "free/trace.h"')
        text = replace_one(text, 'RngState rng;P8gLocal local;',
                           'RngState rng;FreeTrace *trace;P8gLocal local;')
    prefix = 'p8g2' if slab else 'free'
    for phase in ('p', 'c', 'e'):
        begin = text.index(f'P5_FN void {prefix}_{phase}(')
        end = text.find('P5_FN void ', begin+1)
        body = text[begin:end]
        if phase == 'p':
            body = replace_one(body, 'if(a[19]==0) {', '''if(a[19]==0) {
            FreeObservation observation={q->trace,&state,stack,*s,0,-1,-1};''')
            body = replace_one(body, 'if(E<G5_ELECTRON_PHOTON_CUT) {',
                               'if(E<G5_ELECTRON_PHOTON_CUT) {observation.begin(FREE_TRACE_PHOTON_CUT);')
            escape = 'if(escaped_photon){'
            body = replace_one(body, escape, escape+'observation.begin(FREE_TRACE_PHOTON_ESCAPE);')
            crossing = 'a[16]=nr;' if slab else 'a[16]=hit.next;'
            body = replace_one(body, crossing, crossing+'''
                free_record(q->trace,FREE_TRACE_PHOTON_CROSS,a,s->calls);''')
            body = replace_one(body, 'if(process==4){', '''observation.begin(FREE_TRACE_PHOTON+process);
            if(process==4){''')
            for photon in ('E,a[0],a[1],a[2],v[0],v[1],v[2]',
                           'p[0],a[0],a[1],a[2],p[1],p[2],p[3]'):
                push = f'++top;p5_photon(stack+top,{photon},int(a[16]),int(a[20]));'
                body = replace_one(body, push, push+'observation.output=top;')
            photo = '++top;p5_initial(stack+top,T,a[0],a[1],a[2],a[3],a[4],a[5],int(a[16]),int(a[20]),t,s);'
            body = replace_one(body, photo, photo+'observation.output=top;')
            for push in (
                'p5_initial(stack+top,p[4],a[0],a[1],a[2],p[5],p[6],p[7],int(a[16]),int(a[20]),t,s);',
                'stack[top].a[17]=2;',
                'p5_initial(stack+top,T,a[0],a[1],a[2],a[3],a[4],a[5],int(a[16]),int(a[20]),t,s);',
            ):
                body = replace_one(body, push, push+'observation.secondary(top);')
            push = 'stack[++top]=first;stack[++top]=second;'
            body = replace_one(body, push, push+'observation.output=top-1;observation.secondary(top-1);observation.secondary(top);')
        elif phase == 'c':
            anchor = '++steps;'
            body = replace_one(body, anchor, '''FreeObservation observation={q->trace,&state,stack,*s,0,-1,-1};
            '''+anchor)
            anchor = 'if(region<0 || region>=g->nl) {' if slab else 'if(region<0) {'
            body = replace_one(body, anchor, anchor+'observation.begin(FREE_TRACE_CHARGED_ESCAPE);')
            anchor = 'if(a[6]<=.01+1e-14 && a[18]!=1) {'
            body = replace_one(body, anchor, anchor+'observation.begin(FREE_TRACE_CHARGED_CUT);')
            anchor = 'int event=p8g_event(step,bb,eb,mb,hb,rb,ab);'
            body = replace_one(body, anchor, anchor+'observation.begin(FREE_TRACE_CHARGED+event);')
            for push in (
                'p5_initial(stack+top,W,a[0],a[1],a[2],ds[0],ds[1],ds[2],int(a[16]),int(a[20]),t,s);',
                'p5_photon(stack+top,photon_k,a[0],a[1],a[2],v[0],v[1],v[2],int(a[16]),int(a[20]));',
                'p5_photon(stack+top,g[0],a[0],a[1],a[2],g[1],g[2],g[3],int(a[16]),int(a[20]));',
                'p5_photon(stack+top,g[4],a[0],a[1],a[2],g[5],g[6],g[7],int(a[16]),int(a[20]));',
            ):
                body = replace_one(body, push, push+'observation.secondary(top);')
        else:
            anchor = 'double v[3];p5_annihilation(s,v);'
            body = replace_one(body, anchor, '''FreeObservation observation={q->trace,&state,stack,*s,0,-1,-1};
                observation.begin(FREE_TRACE_ANNIHILATION_REST);
                '''+anchor)
            for sign in ('', '-'):
                push = (f'p5_photon(stack+top,M,a[0],a[1],a[2],{sign}v[0],{sign}v[1],{sign}v[2],'
                        'int(a[16]),int(a[20]));')
                body = replace_one(body, push, push+'observation.secondary(top);')
        text = text[:begin]+body+text[end:]
    return text
