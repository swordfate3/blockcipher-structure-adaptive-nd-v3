# CHAM ResNet20epoch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. One narrow task, reviews, parentverification, approvedonefit.

**Goal:** Freshsame-seed20epochCHAMResNet notresumeoldbest.
**Architecture:** Originalnetwork/loop/executor unchanged;separatecurrentepochbudgetfromimmutable10epochsourcevalidation;dynamicreportrecipebudget.
**Tech Stack:** ExistingPython/NumPy/Torch/pytest/Ruff/mypy,noinstall.
**Spec:** docs/superpowers/specs/2026-12-08-cham-resnet-20epoch-design.md(userconfirmedshortproposal).

## Global Constraints
- CHAM25same4x16raw64→WordResNet2/85025nodata/model/seedchange;train1048576dev131072test262144batch2048eval4096;epochs20,10240updates23855104forwardrows0cipher/null.
- init26120411sample26120421shuffle26120431/domain2;originalAdam/clip1/FP32/TF32offcosine20epochs. Originalall24BNstrictoriginalreloadfreeze/DEVminBCEtiesearliest/lateTEST.
- Sourcearx-pairs-src-v1-20261205-02 fixed349378B7e381571.../3samepanelpins. SourceArxNetstill10epochgeneric/wiredandbest10/9;sourcecurvechecksuse source.epochs notnewcandidate20.
- 10epochResNetbaselineJSONonlyrunSHA9498a248... notmodelreevaluate;noArxNet/10epochretrain/newCPUgate/install/sciencecallsbeforeformalrun.
- userfull1GPU0fit<=8h/retry0/GitpublishSSHretrieveauthorized;oldcycleclosed. indexHEADandoldfileskeep,logicalcd5eee62. No newConfigfield/model/decoder/loop/reader/executor/controlframework.

## Review Focus
1.Sourceepochindependentbutsourcebestcurvesfullyvalidated(source.epochs),notmerelydeleteallchecks.
2.Otherdata/seed/lr/sourcepinsrestrictionsunchanged,10epochdefaultbehaviorpreserved.
3.Reportcorrect20epochs/10240/23855104andhistorical10epochnonmatchedbudget,UNKNOWNonmissingfields.
4.Configexactold10configexceptepochs,notnewseed/curriculum/resume.
5.Producttestsportableartificialandfakeonly;nooldtestmarkweaken/oldgateexecution.

### Task1: source/currentepochdecoupling and formalrecipe
Modify C/plugins/cipher_lab_plugins/arx_pairs/saved.py,C/plugins/cipher_lab_plugins/innovation1/report.py,C/README.md;createC/configs/resnet-cham-r25-20epoch-matched.json,C/tests/test_cham_resnet_20epoch.py.
- [ ] TDDREDartificialsourceepochs2candidate4→bindpassoldcurrentcodelyreject;malformedsourcecurvesstillrejectagainstsourceepochs;otherdifferencesstillreject.
- [ ] Removeonlycandidate/sourceepoch-equality;validategenericwiredselected/best/length/sequenceusingvalidatedsource.epochs. Do notmodifyConfig/model/train/application/decoder.
- [ ] Rendererbudgetfromsavedrecipe,old10validandnew20accurate;contrastlongerLRcycleandhistoric10epochs. New20configepochs20onlydifferencefromold10.
- [ ] Fake/inertintegrationverifieslongercandidate4epochs train/corecounters8+26rows/lateTEST/source2curves state(lifecyclehelpersfromoldtestsifappropriate),noactualNNforward/update.
- [ ] Runnew+oldCHAM/LEA/namedARXSPNFeistel safe(plugin_isolationnot-science),Ruffstrictmypy3py,cleanfakeCLI/publicJSONbindparent;Taskreview+whole7path(5product+2docs)review.

### Task2: publish/run/accept
- [ ] Parentfreezeexact7pathsreviewed/sourceoldindexHEADprotected,independentindexcommitparentcd5eee62/push<=4.
- [ ] SoleownerreuseCHAMsuccessful3stepcontrolsparametricmetadataONLY20changes/rootid/config/release. NewrootG:\lxy\shared-m-cipher-nd-runs\20261208-resnet-cham-r25-20epoch-01 idcham-resnet-pairs-src-v1-cham-r25-20epoch-20261208-01. GPU0onceadmissiondirectforegroundcmdCLI/noextraCPUgate. Noambiguousnative/retry.
- [ ] StrictretrievefulloriginalmanifestdictCOUNT+allSHA/recipe/source/10240/23855104/20curves/best/170sourceGitblob/originalRUNNING+nativeexit0. JSONstreamSHAonlynotdecode/re-evaluate.
- [ ] Chinese10vs20savedreportwithactualcurves/figures/source,HTTPbyteequal,limits/cycleclosed. Noautomaticextraepochs/seeds.
