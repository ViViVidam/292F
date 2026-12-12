"""join graph distances (graph.jsonl: g_DC, g_UC) onto RankLLaMA-scored pairs on (qid, docid, band)"""
import json, sys
scored, graph, out = sys.argv[1:4]
g = {}
for l in open(graph):
    r = json.loads(l)
    g[(r['qid'], r['docid'], r['band'])] = (r['g_DC'], r['g_UC'], r['dot'])
n = 0
with open(out, 'w') as f:
    for l in open(scored):
        r = json.loads(l)
        dc, uc, dot = g[(r['qid'], r['docid'], r['band'])]
        assert abs(dot - r['dot']) < 1e-6
        r['g_DC'], r['g_UC'] = dc, uc
        f.write(json.dumps(r) + '\n'); n += 1
print('merged', n, '->', out)
