"""PC study, CWRU 12 kHz. Run from repo root: .venv/Scripts/python.exe phase1.py
Requires notebook 05 feature tables, manifest and training outputs.
Use a fresh result directory for a new dataset or modified settings.
Individual stages: build, select, initial, extra 0, extra 1, audit, summary.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import f1_score, accuracy_score
from src import config as cfg, dsp, splitting, mlp_experiment as mlp, io_utils
from src.features_full import extract_envelope_features_from_envelope
from src.band_survey import harmonic_contrasts_db

out = Path(os.getenv("CWRU_STAGE1_RESULTS","reports/BaoCao/step2"))
out.mkdir(parents=True, exist_ok=True)
tables = next(Path("notebooks").glob("giai_doan_1*/outputs/tables"))
meta = pd.read_csv(next(tables.glob("features_26*/manifest_with_folds.csv")))
meta.file_path = meta.file_id.map(lambda name: Path("data/clean") / (name + ".mat"))
base = pd.read_parquet(next(tables.glob("features_22*/features_mlp_hybrid.parquet")))
cols = list(cfg.CWRU_12_MERGED_FEATURE_COLUMNS)
classes = cfg.CLASSES_4
fs = 12000
seed = 42
bands = [(2000,4000),(2300,3800),(2500,3500),(2000,5000),(1000,3000)]
main = bands[0]
def name(b):
    return f"{b[0]}_{b[1]}"

def splits():
    """Partition Normal files by load modulo 3 for the diameter protocol.
    Each file is held out once. Only the defect protocol excludes all
    files with the held-out physical_defect_id by construction.
    """
    for i in range(4):
        yield "file", i+1, set(meta.loc[meta.fold_seed_42 == i,"file_id"])
    for mode, fn in [("load",splitting.leave_one_load_out_splits),("defect",splitting.leave_one_defect_out_splits)]:
        for i, (train,test) in enumerate(fn(meta),1):
            assert set(train).isdisjoint(test)
            yield mode,i,set(test)
    for i,size in enumerate((7,14,21),1):
        mask = meta.fault_diameter_mils.eq(size) | (meta.label.eq("Normal") & (meta.load_hp % 3 == i-1))
        yield "size",i,set(meta.loc[mask,"file_id"])

def train(method, data, mode, fold, test, features):
    path = out / f"{mode}-{fold}-{method}.csv"
    if path.exists():
        saved = pd.read_csv(path)
        if len(saved)==len(test) and set(saved.file_id)==test:
            return
    tr = data.loc[~data.file_id.isin(test)]
    te = data.loc[data.file_id.isin(test)]
    assert set(tr.label)==set(classes) and set(te.file_id)==test
    model,scaler,_ = mlp._fit_one_fold(tr,features,seed,fold,classes,dict(zip(classes,range(4))),**cfg.CWRU_12_MLP_SETTINGS)
    probs = model(scaler.transform(te[features].to_numpy(dtype=np.float32)),training=False).numpy()
    rows = mlp.aggregate_file_predictions(te,probs,classes)
    pd.DataFrame(rows).assign(protocol=mode,fold=fold,method=method).to_csv(path,index=False)
    print(path,flush=True)

def initial():
    for mode,fold,test in splits():
        train(name(main),base,mode,fold,test,cols)
        for method in ["hilbert","hilbert_block"]:
            data = pd.read_parquet(next(tables.glob(f"features_22*/features_mlp_{method}.parquet")))
            train(method,data,mode,fold,test,cols)
        if mode=="file":
            for variant,prefix in [("time","time_"),("env","envelope_"),("no_order",("time_","envelope_"))]:
                train(variant,base,mode,fold,test,[c for c in cols if c.startswith(prefix)])



def raw(row):
    return io_utils.load_de_signal_resampled(row.file_path,row.resolved_sample_rate_hz,fs).astype(float)

def kurtogram(x):
    """Adapted 1/3 binary tree, complex excess kurtosis, depth 4.
    Filter design https://amaggi.github.io/waveloc/_modules/kurtogram.html
    Conjugate high branch to keep ascending positive frequency at each node.
    """
    tree = [x-x.mean()]
    scores = {}
    for depth in range(4):
        children = []
        for count in ([2,3] if depth < 3 else [2]):
            width = 6000 // (count*len(tree))
            taps = 8*count+1
            for j,values in enumerate(tree):
                for k in range(count):
                    low = (j*count+k)*width
                    fir = signal.firwin(taps,0.8/count)*np.exp(1j*np.pi*(k+.5)*np.arange(taps)/count)
                    sub = signal.lfilter(fir,[1.],values)[count-1::count]
                    if count==2:
                        children.append(sub if k==0 else sub.conj())
                    if low>0 and low+width<6000:
                        power = abs(sub[taps:]-sub[taps:].mean())**2
                        scores[(low,low+width)] = max(0.,(power**2).mean()/power.mean()**2-2)
        tree = children
    return scores

def kurt_bands():
    rows = []
    for r in meta.itertuples():
        scores = kurtogram(raw(r)[2048:26048])
        rows.extend(dict(file_id=r.file_id,low=a,high=b,kurtosis=v) for (a,b),v in scores.items())
    table = pd.DataFrame(rows)
    table.to_csv(out/"kurtosis.csv",index=False)
    selected = {}
    for mode,fold,test in splits():
        if mode=="file":
            train = table.loc[~table.file_id.isin(test)]
            selected[fold] = train.groupby(["low","high"]).kurtosis.mean().idxmax()
    return selected

def demod(x,band,method):
    """LPF outputs before DC removal. Hilbert reference delayed by one sample.
    The raw rectifier has no amplitude calibration or artificial delay.
    """
    bp = dsp.bandpass_filter(x,fs,*band)
    analytic = signal.hilbert(bp)
    i = np.roll(bp,1)
    i[0] = 0
    q = np.roll(analytic.imag,1)
    q[0] = 0
    c = dsp.hybrid_sin_wc(fs,band)
    diff = np.zeros_like(bp)
    diff[2:] = (bp[2:]-bp[:-2])/(2*c)
    def approx(u,v):
        return dsp.ALPHA_MAX_MINMAX*np.maximum(abs(u),abs(v))+dsp.BETA_MIN_MINMAX*np.minimum(abs(u),abs(v))
    ref = np.roll(abs(analytic),1)
    ref[0] = 0
    if method=="rect":
        env = abs(bp)
    elif method=="hil_alpha":
        env = approx(i,q)
    elif method=="diff_exact":
        env = np.hypot(i,diff)
    else:
        env = approx(i,diff)
    return dsp.lowpass_filter(env,fs,750),dsp.lowpass_filter(ref,fs,750)

def build(band,method):
    path = out / (method+".parquet")
    if path.exists() and (out/(method+"_dsp.csv")).exists():
        return
    records = []
    features = {}
    for r in meta.itertuples():
        x = raw(r)
        env,ref = demod(x,band,method)
        usable = slice(2048,None)
        error = env[usable]-ref[usable]
        nrmse = np.sqrt(np.mean(error**2)/np.mean(ref[usable]**2))
        freq,psd = signal.welch(x[usable],fs,nperseg=8192)
        power_pct = 100*psd[(freq>=band[0])&(freq<=band[1])].sum()/psd.sum()
        record = dict(file_id=r.file_id,label=r.label,load=r.load_hp,method=method,
                      power_pct=power_pct,nrmse=nrmse,peak_hz=freq[psd.argmax()])
        if r.label!="Normal":
            target = {"IR":"BPFI","OR":"BPFO","B":"BSF"}[r.label]
            fundamental = cfg.bearing_fault_frequencies(r.rpm)[target]
            for key,values in [("hilbert",ref),("candidate",env)]:
                f,p = signal.welch(dsp.dc_blocker(values)[2048:26048],fs,nperseg=8192)
                record[key] = np.median(harmonic_contrasts_db(f,p,fundamental))
        records.append(record)
        dec = dsp.dc_blocker(env)[::2]
        for start in base.loc[base.file_id==r.file_id,"start_idx"]:
            window = dec[start//2:start//2+1024]
            assert len(window)==1024
            features[r.file_id,start] = extract_envelope_features_from_envelope(window,6000,r.rpm)
    df = pd.DataFrame([features[k] for k in zip(base.file_id,base.start_idx)])
    assert set(df)==set(cols[-7:]) and np.isfinite(df.values).all()
    if method==name(main):
        np.testing.assert_allclose(df[cols[-7:]],base[cols[-7:]],rtol=1e-5,atol=1e-9)
    pd.DataFrame(records).to_csv(out/(method+"_dsp.csv"),index=False)
    df.to_parquet(path)
    print("verified",method,flush=True)

def build_all():
    chosen = kurt_bands()
    print(chosen,flush=True)
    pd.Series({k:name(v) for k,v in chosen.items()},name="band").to_csv(out/"fk.csv",index_label="fold")
    for band in dict.fromkeys(bands+list(chosen.values())):
        build(band,name(band))
    for variant in ["rect","hil_alpha","diff_exact"]:
        build(main,variant)


variants = [name(b) for b in bands[1:]]+["rect","hil_alpha","diff_exact"]
def extra(worker):
    fk = pd.read_csv(out/"fk.csv",index_col="fold").band.to_dict()
    for mode,fold,test in splits():
        if mode!="file":
            continue
        for k,method in enumerate(dict.fromkeys(variants+[fk[fold]])):
            if method==name(main) or k%2!=worker:
                continue
            data = base.copy()
            data[cols[-7:]] = pd.read_parquet(out/(method+".parquet"))
            train(method,data,mode,fold,test,cols)



def q_error(band):
    a,b = band
    freq = np.array([a,b,np.clip(3000,a,b)])
    gain = np.sin(2*np.pi*freq/fs)/dsp.hybrid_sin_wc(fs,band)
    return 100*np.max(abs(gain-1))

def select():
    """Rank by the weakest fault-class median on training Hilbert envelopes.
    Resolve ties by Q gain error then waveform NRMSE. Compute the test
    metrics separately using exactly one prediction for every held-out file.
    """
    fk = pd.read_csv(out/"fk.csv",index_col="fold").band.to_dict()
    scores = pd.concat([pd.read_csv(path) for path in out.glob("*_dsp.csv")],ignore_index=True)
    scores["q_pct"] = scores.method.map({name(b):q_error(b) for b in bands+[tuple(map(int,b.split("_"))) for b in fk.values()]})
    scores.to_csv(out/"signals.csv",index=False)
    scores.groupby(["method","label","load"])[["power_pct","candidate","hilbert","nrmse","peak_hz"]].median().to_csv(out/"spectrum.csv")
    rows = []
    for mode,fold,test in splits():
        if mode!="file":
            continue
        for method in dict.fromkeys([name(b) for b in bands]+[fk[fold]]):
            tr = scores.loc[(scores.method==method)&~scores.file_id.isin(test)]
            class_scores = tr.groupby("label").hilbert.median().dropna()
            assert len(class_scores)==3 and len(tr)==30
            rows.append(dict(fold=fold,band=method,weak_db=class_scores.min(),weak_label=class_scores.idxmin(),
                             q_pct=tr.q_pct.iloc[0],nrmse=tr.nrmse.mean(),fk=method==fk[fold]))
    choices = pd.DataFrame(rows).sort_values(["fold","weak_db","q_pct","nrmse"],ascending=[True,False,True,True])
    choices["selected"] = ~choices.fold.duplicated()
    choices.to_csv(out/"selection.csv",index=False)
    for tag,mask in [("selected",choices.selected),("kurtogram",choices.fk)]:
        parts = []
        for r in choices[mask].itertuples():
            test = set(meta.loc[meta.fold_seed_42==r.fold-1,"file_id"])
            parts.append(scores.loc[(scores.method==r.band)&scores.file_id.isin(test)].assign(method=tag,band=r.band))
        scores = pd.concat([scores,*parts],ignore_index=True)
    scores.to_csv(out/"signals_oof.csv",index=False)
    faults = scores.dropna(subset=["candidate"])
    summary = scores.groupby("method").agg(q_max_pct=("q_pct","max"),nrmse=("nrmse","mean"))
    for key in ["candidate","hilbert"]:
        byclass = faults.groupby(["method","label"])[key].median().unstack()
        summary[key+"_db"] = byclass.mean(axis=1)
        summary[key+"_min_db"] = byclass.min(axis=1)
    summary.to_csv(out/"bands.csv")
    print(choices.loc[choices.selected])
    print(summary.round(4).to_string())

def filters():
    high = max(cfg.bearing_fault_frequencies(r.rpm)["BPFI"] for r in meta.itertuples())*3
    def response(cut):
        sos = signal.butter(2,cut,fs=fs,output="sos")
        _,h = signal.freqz_sos(sos,worN=[high,3000.],fs=fs)
        return 20*np.log10(abs(h))
    from scipy.optimize import brentq
    lower = brentq(lambda c:response(c)[0]+1,100,2000)
    upper = brentq(lambda c:response(c)[1]+20,100,2000)
    pd.DataFrame([dict(cutoff=c,h3=high,h3_db=response(c)[0],nyquist_db=response(c)[1])
                  for c in [500,lower,750,upper]]).to_csv(out/"lpf.csv",index=False)



def summarize():
    choices = pd.read_csv(out/"selection.csv")
    frames = []
    for mode,fold,test in splits():
        methods = [name(main),"hilbert","hilbert_block"]
        if mode=="file":
            methods.extend(["env","time","no_order",*variants])
            methods.extend(choices.loc[(choices.fold==fold)&choices.fk,"band"])
        for method in dict.fromkeys(methods):
            pred = pd.read_csv(out/f"{mode}-{fold}-{method}.csv")
            assert set(pred.file_id)==test and len(pred)==len(test)
            assert pred.n_windows.sum()==base.file_id.isin(test).sum()
            frames.append(pred)
    all_pred = pd.concat(frames,ignore_index=True)
    aliases = []
    for tag,flag in [("selected","selected"),("kurtogram","fk")]:
        for row in choices[choices[flag]].itertuples():
            mask = (all_pred.protocol=="file") & (all_pred.fold==row.fold) & (all_pred.method==row.band)
            aliases.append(all_pred[mask].assign(method=tag,band=row.band))
    pred = pd.concat([all_pred,*aliases],ignore_index=True)
    pred = pred.merge(meta[["file_id","load_hp","fault_diameter_mils","label"]],validate="many_to_one")
    assert (pred.y_true==pred.label).all()
    pred.to_csv(out/"predictions.csv",index=False)
    rows = []
    for (mode,method),group in pred.groupby(["protocol","method"]):
        if method not in [name(main),*variants,"hilbert","hilbert_block","env","time","no_order","selected","kurtogram"]:
            continue  # Only needed on the folds selecting this band.
        assert len(group)==group.file_id.nunique()==40
        truth = group.y_true
        guess = group.y_pred
        recalls = (truth==guess).groupby(truth).mean()
        rows.append(dict(protocol=mode,method=method,accuracy=accuracy_score(truth,guess),
                         macro_f1=f1_score(truth,guess,labels=classes,average="macro"),
                         **{"recall_"+k:v for k,v in recalls.items()},
                         errors=" ".join(sorted(group.loc[truth!=guess,"file_id"]))))
    result = pd.DataFrame(rows)
    result.to_csv(out/"metrics.csv",index=False)
    original = pd.read_csv(next(Path("notebooks").glob("giai_doan_2*/outputs/*/predictions_file_level.csv")))
    for method,ref in [(name(main),"hybrid"),("hilbert","hilbert_offline"),("hilbert_block","hilbert_block")]:
        old = original.loc[(original.seed==seed)&(original.method==ref)].set_index("file_id")
        new = pred.loc[(pred.protocol=="file")&(pred.method==method)].set_index("file_id")
        assert (old.y_pred==new.loc[old.index,"y_pred"]).all()
    comparison = pd.read_csv(out/"bands.csv")
    comparison = comparison.merge(result.loc[result.protocol=="file",["method","accuracy","macro_f1"]],on="method")
    comparison.to_csv(out/"comparison.csv",index=False)
    errors = pred.loc[pred.y_true!=pred.y_pred]
    errors.groupby(["protocol","method","fold","y_true","y_pred"]).size().rename("count").to_csv(out/"errors.csv")
    print(result[["protocol","method","accuracy","macro_f1"]].round(5).to_string(index=False))

def audit():
    # Validate preprocessing of the two cached Hilbert methods on the same
    # 4,563 windows as Hybrid. The waveform benchmark disables DC removal.
    quality = []
    for method,fn,opts in [("hilbert",dsp.hilbert_envelope,{}),
                           ("hilbert_block",dsp.hilbert_block_envelope,{"float32":True})]:
        table = pd.read_parquet(next(tables.glob(f"features_22*/features_mlp_{method}.parquet")))
        assert table[["file_id","start_idx"]].equals(base[["file_id","start_idx"]])
        for row in meta.itertuples():
            x = raw(row)
            env = fn(x,fs,band=main,**opts)[::2]
            subset = table[table.file_id==row.file_id]
            arr = [extract_envelope_features_from_envelope(env[s//2:s//2+1024],6000,row.rpm)
                   for s in subset.start_idx]
            values = pd.DataFrame(arr)[cols[-7:]].values
            np.testing.assert_allclose(values,subset[cols[-7:]].values,rtol=1e-5,atol=1e-9)
            reference = dsp.hilbert_envelope(x,fs,band=main,remove_dc=False)[2048:]
            candidate = fn(x,fs,band=main,remove_dc=False,**opts)[2048:]
            quality.append(dict(file_id=row.file_id,method=method,
                                nrmse=np.sqrt(np.mean((candidate-reference)**2)/np.mean(reference**2))))
    pd.DataFrame(quality).to_csv(out/"hilbert_audit.csv",index=False)

def run(stage):
    if stage=="build":
        build_all()
    elif stage=="select":
        select()
        filters()
    elif stage=="initial":
        initial()
    elif stage=="extra":
        for worker in ([int(sys.argv[2])] if len(sys.argv)>2 else [0,1]):
            extra(worker)
    elif stage=="audit":
        audit()
    elif stage=="summary":
        summarize()
    else:
        raise ValueError(stage)

if __name__=="__main__":
    if len(sys.argv)>1:
        run(sys.argv[1])
    else:
        for stage in ["build","select","audit","initial","extra","summary"]:
            run(stage)

