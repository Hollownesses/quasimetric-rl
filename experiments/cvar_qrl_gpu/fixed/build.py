"""Prepare a separate fixed-weight runner. Only fixed/generated is written.
Make a reviewable diff against the exact CVaR code running on GPU 2.
"""
from pathlib import Path
from hashlib import sha256
from difflib import unified_diff
import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TARGET = HERE/'generated'
DIGESTS = {
    'train.py':'dc7b1e2d29fde733d8b6e702aaf8c6886f0ad8ebacfdafbd93be261df7ac3c09',
    'checkpoint.py':'1228ffdc39839a4cb3cdadeb4d181dbf2025515a71ece91a046781e0fd08dbc9',
    'assessment.py':'6a0438aba075b070b3a366fff196ad0974d27f891990ea93527268a82792dba1',
    'bundle/manifest.json':'4267d36dc3930b771831bff486defbd8145ae66fb18b6248d9d7dc7c8b03883e',
}
EDITS = {
    'train.py': [
        ('only PointMaze CVaR','the PointMaze fixed-weight control'),
        ("HERE = Path(__file__).resolve().parent\nBUNDLE = HERE/'bundle'",
         "HERE = Path(__file__).resolve().parents[1]\nBUNDLE = HERE.parent/'bundle'\nsys.path.insert(1,str(HERE))"),
        ('from experiments.ar_qrl_cvar.train import (CurrentTail, create, tree_hash, jax, Log,\n                                             np, read, digest, PIN, CAP)\nfrom experiments.ar_qrl_cvar import test as risk_test',
         'from experiments.ar_qrl.train import create, tree_hash, jax, Log, np, read, digest, PIN\nfrom experiments.ar_qrl_panel.model import PanelReplay\nfrom pair import check_fixed, check_pair'),
        ("REF = read(BUNDLE/'reference.json')","REF = read(BUNDLE/'reference.json')\nEXPECTED = read(HERE/'expected.json')"),
        (" and REF['cap']==CAP",""),
        ("template = create(log, seed, 'ar')","template = create(log, seed, 'fixed')"),
        ("algorithm='CVaR-QRL'","algorithm='fixed-panel-L2'"),
        ("risk_test.OUT=run\n        risk_test.test()","put(run/'test.json',check_fixed())"),
        ("panel=1024,cap=CAP","panel=1024,weights='uniform',adaptive=False"),
        ("panel=CurrentTail(log,seed)","panel=PanelReplay(log,seed,adaptive=False)"),
        ("if str(i) in REF['first100']:","if str(i) in EXPECTED['first100']:"),
        ("assert panel.hashes()==REF['first100'][str(i)]","assert panel.hashes()==EXPECTED['first100'][str(i)]"),
        ("'Panel indices mismatch'","'Panel indices mismatch'\n                assert panel.hashes()['weight_chain']==EXPECTED['weights'][str(i)]"),
        ("print('committed',path,record['tree'],flush=True)","print('committed',path,record['tree'],flush=True)\n                if not local:\n                    check_pair(run,record)"),
    ],
    'checkpoint.py':[
        ("from experiments.ar_qrl_cvar.train import CurrentTail, tree_hash, digest, read",
         "from experiments.ar_qrl.train import tree_hash, digest, read\nfrom experiments.ar_qrl_panel.model import PanelReplay"),
        ("CurrentTail(log, identity['seed'])","PanelReplay(log, identity['seed'], adaptive=False)"),
    ],
    'assessment.py':[
        ("Path(__file__).resolve().parent/'bundle/paired_cases.json'",
         "Path(__file__).resolve().parents[2]/'bundle/paired_cases.json'"),
    ],
}


def build():
    for name,h in DIGESTS.items():
        if sha256((BASE/name).read_bytes()).hexdigest()!=h:
            raise ValueError(f'Unexpected input {name}')
    TARGET.mkdir(exist_ok=True)
    diff=[]
    for name, edits in EDITS.items():
        original=(BASE/name).read_text()
        src=original
        for before,after in edits:
            if src.count(before)!=1:
                raise ValueError(f'Ambiguous change {name}: {before}')
            src=src.replace(before,after,1)
        compile(src,name,'exec')
        diff.extend(unified_diff(original.splitlines(True),src.splitlines(True),name,'fixed/'+name))
        temp=TARGET/(name+'.tmp')
        temp.write_text(src)
        os.replace(temp,TARGET/name)
    (TARGET/'changes.diff').write_text(''.join(diff))
    print('Verified source hashes. Fixed runner in',TARGET)


if __name__=='__main__':
    build()
