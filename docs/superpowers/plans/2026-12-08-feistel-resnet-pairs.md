# Feistel-family raw ResNet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox syntax for tracking.

**Goal:** Same original85025parameter ResNet, two existing single-pair Feistel cipher tasks; no new architecture.
**Architecture:** Extend explicit recipe and existing bounded historical-panel compatibility; all numerical core/lifecycle reused. No new reader/executor/gate/remote orchestration.
**Tech Stack:** Existing Python3.12+/NumPy/Torch/pytest/Ruff/mypy, no installation.
**Spec:** docs/superpowers/specs/2026-12-08-feistel-resnet-pairs-design.md (records user-confirmed short proposal).

## Global Constraints
- SIMON64/128r13 andSIMECK64/128r16,delta(0,0x40), rawC0/C1[N,1,2,64], onepair/independentkeyperpair. NoFeistelSEExpert/relationwords/XOR/backstep.
- WordResNet2/85025 unchanged; original train_step,optimizer,selection,all24BNmutable strictoriginalreload/freeze lateTEST unchanged.
- Each9M/1M/262144,10epochs,batch5000/eval4096,18000updates100262144rows0newcipher/null; init26120811/12 shuffle26120831/32 sample26111742identityonly.
- Config no new dataclass fields; explicit feistel-resnet-pairs-src-v1 onecipher. Old configs/tests/gates/sourcefieldgoldens unchanged.
- PinnedM/A records only; same M SHA and deriveAroot; historicalKroot remains alias-protectedwithoutKread forFeistel, RAWrootnotneeded. Readonlysourcepaths no reparse. TESTinputAopaqueoldlogits neveropen; MscorefromMsummary.
- Permitted engineering only artificial NPZ/fakeNN/inertCPUmetadata tests. No actualNN/backstep/ciphers/privateentropy/GPU/RSS/SSH/install/Gitwrites. Oldgate neverrun, no newgateframework.
- Preservelogicalbase385214de/actualHEAD7282/main+linkedindexes; no reset/stash/clean/newworktree/deletehistorical.
- User confirmed two fit target, but GPU/SSH/publish resourcecycle needs one new explicit permission before executing. Do not inheritoldallowance.

## Review Focus
1. Feistel must select2words notLEA4; graphnamedFeistel notSPN; no preprocessingoverride.
2. SIMON/SIMECKexactAbytesnotMrescoredbytes; boundMreuse_source chainwith lateTEST.
3. ExistingPRESENT/SKINNY/backstep behavior and Configsourcefieldgoldens unchanged.
4. Inputroot/destinationaliasincludingKparentjunction guards; no historicalPT/logitdecode.
5. Reuseclass/function/renderer, no copiedmodels/executor and nofilesystemchecksperbatch.

### Task 1: Minimal finite-task extension
**Modify:** cipher-lab/plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py; cipher-lab/plugins/cipher_lab_plugins/innovation1/report.py; cipher-lab/README.md.
**Create:** cipher-lab/configs/resnet-simon-r13-matched.json, resnet-simeck-r16-matched.json; cipher-lab/tests/test_feistel_resnet_pairs.py.
**Consumes:** SpnSavedPanels.bind(config,destination_root,destination_id)/.panel(split)/.reuse; WordResNet(block_words=2); existing render_spn_resnet_pairs(saved).
**Produces:** FEISTEL_RESNET_METHOD='feistel-resnet-pairs-src-v1'; config.modes=('resnet',); singletontasks; same reader with exact finite additionalpins. report function may internally select Feistel wording basedonmethod; no wrapper/newrenderer copy. Sourceclosure stillsame3plugin+saved_spn exactly once.
- [ ] Read matching sourcecalls/currentAGENTS and W/public-source-records/manifest.json; allneededmetadataA/M provided inworkspace; producttestsneverdependonW/historicalabspath.
- [ ] TDD RED forconfigwhitelist/singletontasks/full2wordgraph/rawforward/formalconfigpins.
- [ ] FiniteadditionalSIMON/SIMECKpins into existing reader, reuse non-SKINNYAmetadata/source/testchain/aliaschecks. No new class/registry/readerdelegate.
- [ ] Add artificialpanels fixtures with bothciphers/foreignmetadata/lateTEST/oldlogitsopaqueness andfakeentry4closurefiles/nocipher/0counters; reuseexistingfixturehelperswheresafe. Do not copy842lineSPNtests; onlynewbranch assertions.
- [ ] GREEN named safe suites withplugin_isolation-m'notscience'; Ruff+strictmypyownedfiles; clean-sourcefakeCLI no actualtorch numerics. WactualJSONbindingoptionalparentacceptancenotproductdependency.
- [ ] Report exactchangedfiles/commands/REDGREEN/limitations. No commits; parentassemblesdiff thenindependentSpec+Qualityreview.

### Task 2: Parent acceptance and user handoff
- [ ] Parentfresh具名safe/statics/clean-sourceCLI andactualA/MpublicJSONbindonly; verifyunchangedoldprotectedfiles/indexes/HEAD.
- [ ] Independentwhole-deltareview usesexactlogicalbase385214depaths; closefindingswithouttouchingoldgates/assertions.
- [ ] Reportengineeringready withoneconsolidatedpermissionquestion coveringnewGitpublication/SSH/GPU0singlefitpercipher<=8heach/retry0/retrieval. No newCPUgate neededforunchangedmodelpath; usermayoverride.
