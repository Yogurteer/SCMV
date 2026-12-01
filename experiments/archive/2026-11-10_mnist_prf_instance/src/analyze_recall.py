"""Post-hoc diagnostics of the frozen instance; no EDB or original result changes."""
import csv,json,time
from common import *

OUT=ROOT/'analysis_suco_emvp'

def candidates(votes,budget):
    ids=np.flatnonzero(votes)
    return ids[np.lexsort((ids,-votes[ids].astype(np.int64)))[:budget]]

def main():
    OUT.mkdir(exist_ok=True);t=time.perf_counter()
    db=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');q=np.load(ROOT/'inputs/q_quantized.npy')
    cells=np.load(ROOT/'audit/private_db_cells.npy');cbar=np.load(ROOT/'audit/private_codebook.npz')['quantized']
    gt=np.load(ROOT/'results/full_scan_ground_truth.npz')['quantized_top10_ids']
    scores=np.rint(db.astype(np.float64)@q.astype(np.float64).T).astype(np.int64)
    sizes=np.array([np.bincount(cells[:,u],minlength=2500) for u in range(8)])
    postings=[]
    for u in range(8):
        order=np.argsort(cells[:,u],kind='stable');st=np.r_[0,np.cumsum(sizes[u])]
        postings.append([order[st[c]:st[c+1]] for c in range(2500)])
    diag=[];gtdetails=[];eff=[];modes={};actual_candidates={};probes_cache=[]
    for qi in range(20):
        dec=np.load(ROOT/'results'/f'q{qi:03d}'/'decoded.npz')
        dist=plain_ctr_dist(q[qi],cbar).reshape(8,2,50);orders=[];fixedvotes=np.zeros(100000,dtype=np.uint16)
        for u in range(8):
            order=np.argsort((dist[u,0,:,None]+dist[u,1,None,:]).reshape(-1),kind='stable');orders.append(order)
            hits=int(sizes[u,order[:75]].sum());eff.append(hits/100000)
            fixedvotes+=np.isin(cells[:,u],order[:75]).astype(np.uint16)
        probes_cache.append(orders)
        selected=dec['candidate_ids'];cut=int(fixedvotes[selected[-1]])
        cutoff_group=np.flatnonzero(fixedvotes==cut);above=int(np.count_nonzero(fixedvotes>cut))
        truevotes=fixedvotes[gt[qi]];selectedset=set(selected.tolist())
        misses={'not_opened':0,'below_cutoff_vote':0,'cutoff_tie_id':0}
        for rank,ii in enumerate(gt[qi]):
            v=int(fixedvotes[ii]);got=int(ii) in selectedset
            reason='retained' if got else ('not_opened' if v==0 else ('below_cutoff_vote' if v<cut else 'cutoff_tie_id'))
            if not got:misses[reason]+=1
            gtdetails.append(dict(query=qi,true_rank=rank+1,id=int(ii),votes=v,cutoff_vote=cut,retained=got,reason=reason,
                sc_rank=int(np.count_nonzero(fixedvotes>v)+np.count_nonzero((fixedvotes==v)&(np.arange(100000)<ii))+1)))
        diag.append(dict(query=qi,alpha_points_by_segment=[float(sizes[u,orders[u][:75]].sum()/100000) for u in range(8)],
            hit_union=int(np.count_nonzero(fixedvotes)),cutoff_vote=cut,points_strictly_above_cutoff=above,
            cutoff_tie_group_size=len(cutoff_group),cutoff_tie_slots=300-above,true_gt_vote_histogram=np.bincount(truevotes,minlength=9).tolist(),
            vote_histogram=np.bincount(fixedvotes,minlength=9).tolist(),misses=misses))
        # Fixed-cell probes: budget ablation without new codebooks.
        for ncells in [25,50,75,125,250]:
            vv=np.zeros(100000,dtype=np.uint16)
            for u in range(8):vv+=np.isin(cells[:,u],orders[u][:ncells]).astype(np.uint16)
            for budget in [300,500,1000,2000]:
                ids=candidates(vv,budget);result=topk(ids,scores[ids,qi]);key=f'fixed_cells={ncells},B={budget}'
                modes.setdefault(key,[]).append(len(set(result.tolist())&set(gt[qi].tolist()))/10)
                threshold=int(vv[ids[-1]]);expanded=np.flatnonzero(vv>=threshold)
                expanded_top=topk(expanded,scores[expanded,qi]);key2=key+',include_boundary_ties'
                modes.setdefault(key2,[]).append(len(set(expanded_top.tolist())&set(gt[qi].tolist()))/10)
                actual_candidates.setdefault(key2,[]).append(len(expanded))
        # Paper-style point-quota activation: full sorted-cell prefix until >=alpha*N.
        for alpha in [.01,.03,.05,.1]:
            vv=np.zeros(100000,dtype=np.uint16);cellnums=[];pointnums=[]
            for u in range(8):
                cs=np.cumsum(sizes[u,orders[u]]);stop=int(np.searchsorted(cs,int(alpha*100000),side='left'))+1
                cellnums.append(stop);pointnums.append(int(cs[stop-1]));vv+=np.isin(cells[:,u],orders[u][:stop]).astype(np.uint16)
            for budget in [300,500,1000,2000]:
                ids=candidates(vv,budget);result=topk(ids,scores[ids,qi]);key=f'point_alpha={alpha},B={budget}'
                modes.setdefault(key,[]).append(len(set(result.tolist())&set(gt[qi].tolist()))/10)
                threshold=int(vv[ids[-1]]);expanded=np.flatnonzero(vv>=threshold)
                expanded_top=topk(expanded,scores[expanded,qi]);key2=key+',include_boundary_ties'
                modes.setdefault(key2,[]).append(len(set(expanded_top.tolist())&set(gt[qi].tolist()))/10)
                actual_candidates.setdefault(key2,[]).append(len(expanded))
            json_write(OUT/f'quota_q{qi:03d}_alpha{alpha}.json',{'alpha':alpha,'cell_counts':cellnums,'point_counts':pointnums})
    # SC-Linear reference separates IMI quantization from collision-score limitations.
    for alpha in [.03,.05]:
        votes=np.zeros((20,100000),dtype=np.uint8)
        for u in range(8):
            z=db[:,u*98:(u+1)*98].astype(np.float64);qq=q[:,u*98:(u+1)*98].astype(np.float64)
            dd=(z*z).sum(1)[:,None]+(qq*qq).sum(1)[None,:]-2*z@qq.T
            for qi in range(20):
                nearest=np.argsort(dd[:,qi],kind='stable')[:int(alpha*100000)];votes[qi,nearest]+=1
        for budget in [300,500,1000,2000]:
            key=f'exact_SCLinear_alpha={alpha},B={budget}';modes[key]=[]
            for qi in range(20):
                ids=candidates(votes[qi],budget);result=topk(ids,scores[ids,qi]);modes[key].append(len(set(result.tolist())&set(gt[qi].tolist()))/10)
    miss_totals={key:sum(d['misses'][key] for d in diag) for key in ['not_opened','below_cutoff_vote','cutoff_tie_id']}
    summary={'frozen_original_recall10':.795,'beta':.003,'cell_probe_ratio':.03,
        'alpha_points_effective':{'mean':float(np.mean(eff)),'min':float(np.min(eff)),'max':float(np.max(eff))},
        'groundtruth_total':200,'groundtruth_retained':200-sum(miss_totals.values()),'miss_totals':miss_totals,
        'mean_union_hits':float(np.mean([d['hit_union'] for d in diag])),
        'mean_cutoff_tie_group':float(np.mean([d['cutoff_tie_group_size'] for d in diag])),
        'cell_occupancy':{'mean':float(sizes.mean()),'min':int(sizes.min()),'max':int(sizes.max()),'empty_cells':int(np.count_nonzero(sizes==0))},
        'ablations':[{ 'setting':k,'recall10_mean':float(np.mean(v)),'per_query':v,
            **({'actual_candidate_count_mean':float(np.mean(actual_candidates[k])),
                'actual_candidate_count_max':int(np.max(actual_candidates[k]))} if k in actual_candidates else {})} for k,v in modes.items()],
        'per_query_diagnostics':diag,'seconds':time.perf_counter()-t,
        'scope':'post-hoc measurements on the existing 20 queries; same codebook; not held-out tuning or author-code reproduction'}
    json_write(OUT/'recall_diagnostics.json',summary)
    with open(OUT/'groundtruth_loss_details.tsv','w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(gtdetails[0]),delimiter='\t');wr.writeheader();wr.writerows(gtdetails)
    np.savez(OUT/'plain_imi.npz',cells=cells,sizes=sizes)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['ablations','per_query_diagnostics']},indent=2),flush=True)
    print(json.dumps([{'setting':x['setting'],'recall':x['recall10_mean']} for x in summary['ablations']],indent=2),flush=True)

if __name__=='__main__':main()
