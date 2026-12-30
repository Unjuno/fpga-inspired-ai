# FPGA-inspired AI

Research on transferring FPGA/EDA design principles to machine learning and autoregressive Transformer language models: resource sharing, logic rewriting, technology mapping, partial reconfiguration and streaming dataflow.

**Status:** exploratory CPU research, not a validated production LLM. Negative results and baseline comparisons are retained. No claim of hardware-level FPGA performance or novelty.

## Reproduction

Original stages 01–14 contain 458 archived files (including 108 checkpoints). See [IMPORT.md](IMPORT.md) and the per-stage READMEs under [experiments](experiments/). All original checkpoint bytes are preserved; one stage 14 checkpoint is split into five binary parts for transport. After cloning:

```sh
python experiments/stage14/restore_checkpoint.py
python verify_archive.py
```

The verifier checks the original 458 files against their recorded SHA-256 digests. It is an integrity check, not a rerun of the experiments.

| Stage | Focus |
|---|---|
| 01 | 36 independent FPGA/EDA principles |
| 02 | LUT input partition and identifiability |
| 03 | Operator and wiring selection, logical certificates |
| 04 | Incremental circuits, GF(2) learning, factoring |
| 05 | Reed–Muller-inspired noise-tolerant learning |
| 06 | Fixed-point, bit-serial inference, real-valued targets |
| 07 | Technology mapping in a small Transformer |
| 08 | Shared latent KV, algebraic rewriting, attention pruning |
| 09 | Local fine-tuning and replaceable blocks |
| 10 | Token-wise routing and packed execution |
| 11 | Certified top-k pruning and partial dot products |
| 12 | Streaming attention, KV buffers and cross-entropy |
| 13 | Jointly optimized Transformer and architecture reuse |
| 14 | Cross-scale transfer, scratch training versus conversion |
| 15 | [Progressive reconfiguration during training — exploratory FAIL](experiments/stage15/README.md) |

## Continued experiments

These CPU and generic logic synthesis experiments follow the [Stage 34 research reset](experiments/stage34/README.md). Run `python experiments/check_continuation.py` to audit recorded table sizes and selected cross-stage identities. Each stage includes its own reproduction instructions.

### Memory scheduling

- [Stage 35 — layer-specific checkpoint placement](experiments/stage35/)
- [Stage 36 — phase-aware periodic checkpointing](experiments/stage36/)
- [Stage 37 — heterogeneous Transformer mapping](experiments/stage37/)

### Constant arithmetic and sparse memory access

- [Stage 38 — signed-digit constant multipliers](experiments/stage38/)
- [Stage 39 — multiple constant multiplication](experiments/stage39/)
- [Stage 40 — bank-balanced sparse projections](experiments/stage40/)
- [Stage 41 — interleaved banks and broadcast](experiments/stage41/)
- [Stage 42 — bounded sparse issue](experiments/stage42/)

### Generic LUT synthesis and pipeline scheduling

- [Stage 43 — synthesized constant multiplier banks](experiments/stage43/)
- [Stage 44 — shared factors and LUT depth](experiments/stage44/)
- [Stage 45 — pipeline placement and delay lines](experiments/stage45/)

### FFN isolation, pruning and local repair

- [Stage 46 — FFN operand isolation](experiments/stage46/)
- [Stage 47 — fixed-cardinality gating](experiments/stage47/)
- [Stage 48 — compact FFN timing](experiments/stage48/)
- [Stage 49 — transfer reversal on repository text](experiments/stage49/)
- [Stage 50 — local repair after channel removal](experiments/stage50/)
- [Stage 51 — width and calibration sweep](experiments/stage51/)
- [Stage 52 — prediction fidelity after repair](experiments/stage52/)

### Joint compression and quantization

- [Stage 53 — width and signed digits](experiments/stage53/)

- [Stage 54 — quantization and repair order](experiments/stage54/)

### Adder trees and bit widths

- [Stage 55 — exact interval sizing](experiments/stage55/)

- [Stage 56 — synthesized dot product ordering](experiments/stage56/)

- [Stage 57 — explicitly narrowed dot products](experiments/stage57/)

### iCE40 mapping and routing

- [Stage 58 — iCE40 carry mapping](experiments/stage58/)
- [Stage 59 — packed cells and register timing](experiments/stage59/)
- [Stage 60 — pipeline placement after routing](experiments/stage60/)

### Block floating point in Transformer FFNs

- [Stage 61 — shared exponents and payload](experiments/stage61/)
- [Stage 62 — offline lane assignment](experiments/stage62/)
- [Stage 63 — folding binary shifts into weights](experiments/stage63/)
- [Stage 64 — equal-payload FP16 control](experiments/stage64/)
- [Stage 65 — trading scale range for resolution](experiments/stage65/)
- [Stage 66 — calibrated exponent windows](experiments/stage66/)

### Integer accumulation in Transformer FFNs

- [Stage 67 — integer alignment](experiments/stage67/)
- [Stage 68 — local rounding errors](experiments/stage68/)
- [Stage 69 — final sum overflow](experiments/stage69/)
- [Stage 70 — saturation versus wrap in the network](experiments/stage70/)
- [Stage 71 — overflow before cancellation](experiments/stage71/)

### Overflow recovery

- [Stage 72 — speculative narrow accumulation](experiments/stage72/)
- [Stage 73 — grouping correlated replay events](experiments/stage73/)
- [Stage 74 — replay queue backpressure](experiments/stage74/)
- [Stage 75 — staggered token scheduling](experiments/stage75/)
- [Stage 76 — overflow detection on iCE40](experiments/stage76/)
- [Stage 77 — accumulator feedback](experiments/stage77/)
- [Stage 78 — four-lane flag sharing](experiments/stage78/)
- [Stage 79 — pipeline the shared flag](experiments/stage79/)

### KV cache transfer

- [Stage 80 — bus inversion and coding](experiments/stage80/)
- [Stage 81 — KV quantization fidelity](experiments/stage81/)
- [Stage 82 — byte lane assignment](experiments/stage82/)
- [Stage 83 — fixed wire budgets](experiments/stage83/)
- [Stage 84 — asymmetric KV precision](experiments/stage84/)
- [Stage 85 — transfer across repository text](experiments/stage85/)

### SiLU approximation and synthesis

- [Stage 86 — folded SiLU correction tables](experiments/stage86/)
- [Stage 87 — logic-only mapping](experiments/stage87/)
- [Stage 88 — binary interval optimization](experiments/stage88/)
- [Stage 89 — decoder placement and timing misses](experiments/stage89/)
- [Stage 90 — precision and error controls](experiments/stage90/)
- [Stage 91 — SiLU pipeline timing recovery](experiments/stage91/)

### Softmax arithmetic and scheduling

- [Stage 92 — base-two exponent approximation](experiments/stage92/)
- [Stage 93 — integer exponent weights](experiments/stage93/)
- [Stage 94 — fixed-point reciprocal refinement](experiments/stage94/)
- [Stage 95 — skippable value groups](experiments/stage95/)
- [Stage 96 — exponential weight hardware](experiments/stage96/)
- [Stage 97 — combined Softmax arithmetic](experiments/stage97/)

### Streaming Softmax

- [Stage 98 — block order and exponential updates](experiments/stage98/)
- [Stage 99 — shift-only reference updates](experiments/stage99/)
- [Stage 100 — integer streaming state](experiments/stage100/)
- [Stage 101 — effective attention after rescaling](experiments/stage101/)

### RMS normalization

- [Stage 102 — reciprocal square root arithmetic](experiments/stage102/)
- [Stage 103 — sensitivity by normalization site](experiments/stage103/)
- [Stage 104 — integer sum and width-specific gain](experiments/stage104/)
- [Stage 105 — final projection ranking](experiments/stage105/)
- [Stage 106 — rank margins on frozen inputs](experiments/stage106/)
- [Stage 107 — selective top-five replay](experiments/stage107/)
- [Stage 108 — coarse projection and shortlist refinement](experiments/stage108/)
- [Stage 109 — bank-local shortlists](experiments/stage109/)
- [Stage 110 — conflict-aware vocabulary placement](experiments/stage110/)
- [Stage 111 — placement from coarse scores](experiments/stage111/)
- [Stage 112 — fixed placement transfer](experiments/stage112/)
- [Stage 113 — threshold feedback](experiments/stage113/)
- [Stage 114 — output diversity](experiments/stage114/)
- [Stage 115 — static vocabulary pruning](experiments/stage115/)
- [Stage 116 — retrained next-token heads](experiments/stage116/)
- [Stage 117 — precision versus bank capacity](experiments/stage117/)
- [Stage 118 — shared placement across heads](experiments/stage118/)
- [Stage 119 — FP32 tie traces](experiments/stage119/)
- [Stage 120 — routed streaming bank selectors](experiments/stage120/)
- [Stage 121 — integer score keys](experiments/stage121/)
- [Stage 122 — model-driven RTL replay](experiments/stage122/)
- [Stage 123 — score shift and saturation](experiments/stage123/)
- [Stage 124 — fixed shift transfer and prediction](experiments/stage124/)
- [Stage 125 — integrated signed selector](experiments/stage125/)
- [Stage 126 — positive-only score keys](experiments/stage126/)
- [Stage 127 — routed unsigned selectors](experiments/stage127/)
- [Stage 128 — common score offset stress](experiments/stage128/)
- [Stage 129 — first-cycle centering](experiments/stage129/)
- [Stage 130 — routed anchor subtraction](experiments/stage130/)
- [Stage 131 — time-multiplexed prefix mean](experiments/stage131/)
- [Stage 132 — prefix subsampling](experiments/stage132/)
- [Stage 133 — parallel mean trees](experiments/stage133/)

### Distributed arithmetic

- [Stage 134 — bit-plane subset sums](experiments/stage134/)
- [Stage 135 — input serialization cost](experiments/stage135/)
- [Stage 136 — serializer sharing](experiments/stage136/)
- [Stage 137 — serializer fanout and output queues](experiments/stage137/)
- [Stage 138 — output bus width](experiments/stage138/)
- [Stage 139 — input partition search](experiments/stage139/)
- [Stage 140 — exhaustive mapped plane checks](experiments/stage140/)
- [Stage 141 — per-row mapping feedback](experiments/stage141/)
- [Stage 142 — cross-output subset reuse](experiments/stage142/)
- [Stage 143 — shared table emitter](experiments/stage143/)
- [Stage 144 — joint partition optimization](experiments/stage144/)
- [Stage 145 — route joint plans](experiments/stage145/)
- [Stage 146 — input register control](experiments/stage146/)
- [Stage 147 — exhaustive joint mapping checks](experiments/stage147/)
- [Stage 148 — mapped primitive counts](experiments/stage148/)
- [Stage 149 — inline output rows](experiments/stage149/)
- [Stage 150 — synthesis pass trace](experiments/stage150/)
- [Stage 151 — width reduction and arithmetic extraction](experiments/stage151/)
- [Stage 152 — repeated width pass after routing](experiments/stage152/)

### Shared output projection codebooks

- [Stage 153 — four-feature weight sharing](experiments/stage153/)
- [Stage 154 — distillation with fixed assignments](experiments/stage154/)
- [Stage 155 — feature placement](experiments/stage155/)
- [Stage 156 — CPU lookup cost](experiments/stage156/)
- [Stage 157 — shuffled assignments and transfer](experiments/stage157/)
- [Stage 158 — fused CPU lookup](experiments/stage158/)
- [Stage 159 — packed low-bit shared centers](experiments/stage159/)
- [Stage 160 — replicated table ports](experiments/stage160/)
- [Stage 161 — integer table products](experiments/stage161/)
- [Stage 162 — multicast scheduling](experiments/stage162/)
- [Stage 163 — overlapping output waves](experiments/stage163/)
- [Stage 164 — integer scale alignment](experiments/stage164/)
- [Stage 165 — serial lookup and accumulation](experiments/stage165/)
- [Stage 166 — prescale on fill](experiments/stage166/)
- [Stage 167 — narrow prescaled products](experiments/stage167/)
- [Stage 168 — rounded table engine](experiments/stage168/)
- [Stage 169 — coefficient-aware range bounds](experiments/stage169/)
- [Stage 170 — direct training with fixed sharing](experiments/stage170/)
- [Stage 171 — learned assignments](experiments/stage171/)
- [Stage 172 — parallel product banks](experiments/stage172/)
- [Stage 173 — assignment collisions and transfer](experiments/stage173/)
- [Stage 174 — quantized learned heads](experiments/stage174/)
- [Stage 175 — exact duplicate elimination](experiments/stage175/)
- [Stage 176 — on-chip assignments and winner selection](experiments/stage176/)
- [Stage 177 — reserved identity groups](experiments/stage177/)
- [Stage 178 — shared prefix sums](experiments/stage178/)
- [Stage 179 — exact suffix screening](experiments/stage179/)
- [Stage 180 — prefix stream RTL](experiments/stage180/)
- [Stage 181 — screening stress tests](experiments/stage181/)
- [Stage 182 — partial ROM spill](experiments/stage182/)
- [Stage 183 — product generator folding](experiments/stage183/)
- [Stage 184 — integrated integer head](experiments/stage184/)
- [Stage 185 — train within prefix budgets](experiments/stage185/)
- [Stage 186 — routed budget sweep](experiments/stage186/)
- [Stage 187 — small dictionaries and rare targets](experiments/stage187/)
- [Stage 188 — frequency-weighted training](experiments/stage188/)
- [Stage 189 — integer accuracy and rare recall](experiments/stage189/)
- [Stage 190 — coverage by frequency band](experiments/stage190/)
- [Stage 191 — balance prefix loads](experiments/stage191/)
- [Stage 192 — residual exception bank](experiments/stage192/)
- [Stage 193 — sparse and clustered exceptions](experiments/stage193/)
- [Stage 194 — activation-aware exception factors](experiments/stage194/)
- [Stage 195 — directly trained exception factors](experiments/stage195/)
- [Stage 196 — matched exception acceptance rates](experiments/stage196/)
- [Stage 197 — pre-execution gates](experiments/stage197/)
- [Stage 198 — exact integer early termination](experiments/stage198/)
- [Stage 199 — dynamic column ordering](experiments/stage199/)
- [Stage 200 — streamed early termination RTL](experiments/stage200/)
- [Stage 201 — pipelined exception multiplier](experiments/stage201/)
- [Stage 202 — resident exception bank and bounds](experiments/stage202/)
- [Stage 203 — reuse the scoring multiplier](experiments/stage203/)
- [Stage 204 — conservative threshold narrowing](experiments/stage204/)
- [Stage 205 — pack projection and threshold RAM](experiments/stage205/)
- [Stage 206 — shared input projection RTL](experiments/stage206/)
- [Stage 207 — combined integer head with backpressure](experiments/stage207/)
- [Stage 208 — exhaustive combined reference](experiments/stage208/)
- [Stage 209 — combined latency distributions](experiments/stage209/)
- [Stage 210 — narrow coefficient codes](experiments/stage210/)
- [Stage 211 — integrated LUT decoder RTL](experiments/stage211/)
- [Stage 212 — correlation-aware code selection](experiments/stage212/)
- [Stage 213 — winner-based exception gating](experiments/stage213/)
- [Stage 214 — quantization-aware exception training](experiments/stage214/)
- [Stage 215 — direct-mapped successor history](experiments/stage215/)
- [Stage 216 — tagged successor RAM](experiments/stage216/)
- [Stage 217 — integrated cached heads](experiments/stage217/)
- [Stage 218 — cache and correction controls](experiments/stage218/)
- [Stage 219 — skip head evaluation on a tagged hit](experiments/stage219/)
- [Stage 220 — cache associativity and longest matches](experiments/stage220/)
- [Stage 221 — two-way FIFO tiers in RTL](experiments/stage221/)
- [Stage 222 — two-tier head bypass](experiments/stage222/)
- [Stage 223 — self-fed greedy rollout](experiments/stage223/)
- [Stage 224 — cache streak and repetition guards](experiments/stage224/)
- [Stage 225 — two-hit cap RTL](experiments/stage225/)
- [Stage 226 — veto repeated outputs on both paths](experiments/stage226/)
- [Stage 227 — recent trigram filter RTL](experiments/stage227/)
- [Stage 228 — paired rollout analysis by window and source](experiments/stage228/)
- [Stage 229 — saturating cache confidence](experiments/stage229/)
- [Stage 230 — successor write admission](experiments/stage230/)
- [Stage 231 — global and local confidence RTL](experiments/stage231/)
- [Stage 232 — early and late cache windows](experiments/stage232/)
- [Stage 233 — net benefit of confidence gates](experiments/stage233/)
- [Stage 234 — Tournament arbitration](experiments/stage234/)
- [Stage 235 — Two distinct successors](experiments/stage235/)
- [Stage 236 — Arbitration under feedback](experiments/stage236/)
- [Stage 237 — Saturating successor counters in RTL](experiments/stage237/)
- [Stage 238 — Pair scan on the integrated integer head](experiments/stage238/)
- [Stage 239 — Selective neural pair comparison](experiments/stage239/)
- [Stage 240 — Write admission for two successors](experiments/stage240/)
- [Stage 241 — Delayed write visibility](experiments/stage241/)
- [Stage 242 — Transfer delayed writes to newer text](experiments/stage242/)
- [Stage 243 — Paired variation across repository stages](experiments/stage243/)
- [Stage 244 — Gate writes separately by context length](experiments/stage244/)
- [Stage 245 — Direct mapping of the prompt tables](experiments/stage245/)
- [Stage 246 — Two-clock prompt lookup with valid bits](experiments/stage246/)
- [Stage 247 — Serial clearing of prompt RAM](experiments/stage247/)
- [Stage 248 — Projected scan cost on greedy histories](experiments/stage248/)
- [Stage 249 — Greedy feedback through the integrated head](experiments/stage249/)
- [Stage 250 — Bit-parallel prompt matching](experiments/stage250/)
- [Stage 251 — Require repeated endpoints for long matches](experiments/stage251/)
- [Stage 252 — Bounded priority selection](experiments/stage252/)
- [Stage 253 — Streaming prompt scan with parallel reducers](experiments/stage253/)
- [Stage 254 — Fixed-history truncation audit](experiments/stage254/)
- [Stage 255 — Share one reducer across suffix lengths](experiments/stage255/)
- [Stage 256 — Replay only when the selected endpoint set changes](experiments/stage256/)
- [Stage 257 — Minimum spacing between matching contexts](experiments/stage257/)
- [Stage 258 — Compare emitted IDs and scoring paths](experiments/stage258/)
- [Stage 259 — Filter overlapping successor evidence](experiments/stage259/)
- [Stage 260 — Delay-line qualification and cooldown RTL](experiments/stage260/)
- [Stage 261 — Stress the observed token equality](experiments/stage261/)

### Temporal reuse in integer output heads

- [Stage 262 — Event-driven projection updates](experiments/stage262/)
- [Stage 263 — Event detector width](experiments/stage263/)
- [Stage 264 — Temporal top-K certificate](experiments/stage264/)
- [Stage 265 — Conservative anchor compression](experiments/stage265/)
- [Stage 266 — Double-buffered bound RTL](experiments/stage266/)
- [Stage 267 — Count unsuccessful certificate attempts](experiments/stage267/)
- [Stage 268 — Progressive candidate expansion](experiments/stage268/)

### Banked shortlist selection and routing

- [Stage 269 — One temporal candidate per bank](experiments/stage269/)
- [Stage 270 — Trade bank count for local depth](experiments/stage270/)
- [Stage 271 — Place competing IDs in separate banks](experiments/stage271/)
- [Stage 272 — Stream winners and the rejected-score cutoff](experiments/stage272/)
- [Stage 273 — Search sparse XOR bank addresses](experiments/stage273/)
- [Stage 274 — Register the rejected score](experiments/stage274/)
- [Stage 275 — Parallel insertion for multiple winners per bank](experiments/stage275/)
- [Stage 276 — Combine placement and local depth](experiments/stage276/)
- [Stage 277 — Systolic rank selection](experiments/stage277/)
- [Stage 278 — Earliest certified bank rank](experiments/stage278/)
- [Stage 279 — Fit certificate checkpoints by dynamic programming](experiments/stage279/)
- [Stage 280 — Compress intermediate cutoffs conservatively](experiments/stage280/)

### Temporal certificates during decoding

- [Stage 281 — Progressive certificates on generated suffixes](experiments/stage281/)
- [Stage 282 — Certificates with changing token eligibility](experiments/stage282/)
- [Stage 283 — Multiple full-scan anchors](experiments/stage283/)
- [Stage 284 — Select one anchor by signature](experiments/stage284/)
- [Stage 285 — Four-way signature selection in RTL](experiments/stage285/)
- [Stage 286 — Sensitivity to serialized lookup overhead](experiments/stage286/)

### Compact activation signatures

- [Stage 287 — Subsample activation signs](experiments/stage287/)
- [Stage 288 — Calibrate sign placement with a locality constraint](experiments/stage288/)
- [Stage 289 — Rotate four packed sign tags](experiments/stage289/)
- [Stage 290 — Price packed sign traffic on newer text](experiments/stage290/)
- [Stage 291 — Center binary tags on per-channel medians](experiments/stage291/)
- [Stage 292 — Signed byte thresholds before the rotating selector](experiments/stage292/)
- [Stage 293 — High-bit threshold sweep](experiments/stage293/)
- [Stage 294 — Narrow signed comparators](experiments/stage294/)
- [Stage 295 — Threshold sharing across beats](experiments/stage295/)
- [Stage 296 — Cost of fixed input order](experiments/stage296/)
- [Stage 297 — LUT4 threshold factoring](experiments/stage297/)
- [Stage 298 — Frozen threshold transfer](experiments/stage298/)
- [Stage 299 — Factoring rounded thresholds](experiments/stage299/)
- [Stage 300 — Paired source bootstrap](experiments/stage300/)
- [Stage 301 — Mixed precision at 96 nominal bits](experiments/stage301/)
- [Stage 302 — Pairwise LUT cost of mixed precision](experiments/stage302/)
- [Stage 303 — Beat-local constant packing](experiments/stage303/)
- [Stage 304 — Charging the byte permutation](experiments/stage304/)
- [Stage 305 — Random allocation sensitivity](experiments/stage305/)
- [Stage 306 — Search by certified scan skips](experiments/stage306/)
- [Stage 307 — Frozen allocation transfer](experiments/stage307/)
- [Stage 308 — Routed cost of search winners](experiments/stage308/)
- [Stage 309 — Search rank transfer](experiments/stage309/)
- [Stage 310 — Source sensitivity of lane allocation](experiments/stage310/)
- [Stage 311 — Placement walks for mixed precision](experiments/stage311/)
- [Stage 312 — Transfer by search budget](experiments/stage312/)
- [Stage 313 — New documents for placement finalists](experiments/stage313/)
- [Stage 314 — Physical cost of placement finalists](experiments/stage314/)
- [Stage 315 — Exhaustive lane exchange barriers](experiments/stage315/)
- [Stage 316 — Locked exchanges and best-prefix rollback](experiments/stage316/)
- [Stage 317 — Transfer through successive passes](experiments/stage317/)
- [Stage 318 — Frozen pass winners on new documents](experiments/stage318/)
- [Stage 319 — Routed pass winners](experiments/stage319/)
- [Stage 320 — Paired effects of locking and rollback](experiments/stage320/)
- [Stage 321 — Multilevel precision placement](experiments/stage321/)
- [Stage 322 — Transfer at each split](experiments/stage322/)
- [Stage 323 — Frozen multilevel finalists](experiments/stage323/)
- [Stage 324 — Routed cost of multilevel finalists](experiments/stage324/)
- [Stage 325 — Coarse search duration](experiments/stage325/)
- [Stage 326 — Transfer versus coarse search duration](experiments/stage326/)
- [Stage 327 — Comparator input pressure](experiments/stage327/)
- [Stage 328 — Routed wire counts by pressure](experiments/stage328/)
- [Stage 329 — Replay all routed allocations](experiments/stage329/)
- [Stage 330 — Predicted pressure versus routed resources](experiments/stage330/)
- [Stage 331 — Expanded calibration frontier](experiments/stage331/)
- [Stage 332 — Route the expanded frontier](experiments/stage332/)
- [Stage 333 — Expanded frontier on the same documents](experiments/stage333/)
- [Stage 334 — Critical paths in nearest-tag arbitration](experiments/stage334/)
- [Stage 335 — Register cuts and query latency](experiments/stage335/)
- [Stage 336 — Age-free comparisons and speculative selection](experiments/stage336/)
- [Stage 337 — Overlapped tag transactions](experiments/stage337/)
- [Stage 338 — Timing transfer across placements](experiments/stage338/)
- [Stage 339 — Formal rank equivalence](experiments/stage339/)
- [Stage 340 — Cached decoding and exact replay](experiments/stage340/)
- [Stage 341 — CPU rollout timing](experiments/stage341/)
- [Stage 342 — Actual full-scan bypass on CPU](experiments/stage342/)
- [Stage 343 — Whole-rollout timing sensitivity](experiments/stage343/)
- [Stage 344 — Native fused integer head](experiments/stage344/)
- [Stage 345 — Share the quantized activation](experiments/stage345/)
- [Stage 346 — Differential native replay](experiments/stage346/)
- [Stage 347 — Output tiles for incremental Transformer A](experiments/stage347/)
- [Stage 348 — Paired rollout timing by output tile](experiments/stage348/)
- [Stage 349 — Tiled trajectory replay](experiments/stage349/)
- [Stage 350 — Fuse activation projection and scoring](experiments/stage350/)
- [Stage 351 — Fused trajectory verification](experiments/stage351/)
- [Stage 352 — Paired holdout rollout benchmark](experiments/stage352/)
- [Stage 353 — Broadcast one weight tile to multiple streams](experiments/stage353/)
- [Stage 354 — Tune stream and tile widths](experiments/stage354/)
- [Stage 355 — Frozen tiles on unseen tuning windows](experiments/stage355/)
- [Stage 356 — Same-tile SIMD control](experiments/stage356/)
- [Stage 357 — Batch fill versus queue delay](experiments/stage357/)
- [Stage 358 — Repeat the noisy two-stream control](experiments/stage358/)
- [Stage 359 — Double-buffered prefill and decode](experiments/stage359/)
- [Stage 360 — Buffer depth and pipeline drain](experiments/stage360/)
- [Stage 361 — Pipeline transfer across feedback modes](experiments/stage361/)
- [Stage 362 — Native feedback loop](experiments/stage362/)
- [Stage 363 — One versus two logical CPUs](experiments/stage363/)
- [Stage 364 — Tail padding and ordered retirement](experiments/stage364/)
- [Stage 365 — Wall-clock dynamic batch dispatch](experiments/stage365/)
- [Stage 366 — Descriptor credits and upstream wait](experiments/stage366/)
- [Stage 367 — Backpressured batch grant RTL](experiments/stage367/)
- [Stage 368 — Grant controller safety proofs](experiments/stage368/)
- [Stage 369 — Switching width under changing arrivals](experiments/stage369/)
- [Stage 370 — Independent KV banks for variable-length lanes](experiments/stage370/)
- [Stage 371 — Refill under known output budgets](experiments/stage371/)
- [Stage 372 — Token-triggered termination and oracle ordering](experiments/stage372/)
- [Stage 373 — Bounding the in-order retirement window](experiments/stage373/)
- [Stage 374 — Demand paging with a progress guarantee](experiments/stage374/)
- [Stage 375 — Bank rotation for paged KV reads](experiments/stage375/)
- [Stage 376 — Independent ordered KV read streams](experiments/stage376/)
- [Stage 377 — Live KV ownership under page reuse](experiments/stage377/)
- [Stage 378 — Shared paged KV in native greedy decoding](experiments/stage378/)
- [Stage 379 — CPU cost of physical KV indexing](experiments/stage379/)
- [Stage 380 — Payload savings versus unlimited dense refill](experiments/stage380/)
- [Stage 381 — Split prefix scans and position-parallel attention](experiments/stage381/)
- [Stage 382 — Measuring the cost of transposing prefix keys](experiments/stage382/)
- [Stage 383 — Full pipeline crossover on a second prompt set](experiments/stage383/)
- [Stage 384 — Direct transposed prefill and cap-aware reservation](experiments/stage384/)
- [Stage 385 — Separating pool size from the progress reserve](experiments/stage385/)
- [Stage 386 — Reusing one layer of key scratch](experiments/stage386/)
- [Stage 387 — Combining layer scratch with cap-sized pools](experiments/stage387/)
- [Stage 388 — Sizing mixed-cap pools by the eight largest requests](experiments/stage388/)
- [Stage 389 — Mixed caps in native SIMD decode](experiments/stage389/)
- [Stage 390 — Resident memory high-water marks for KV policies](experiments/stage390/)
- [Stage 391 — Prefill microbatch size and peak RSS](experiments/stage391/)
- [Stage 392 — Warm timing and numerical checks for prefill widths](experiments/stage392/)
- [Stage 393 — Double-buffered prefill and chunk-local refill](experiments/stage393/)
- [Stage 394 — When overlap pays for a group boundary](experiments/stage394/)
- [Stage 395 — Cap ordering across double-buffer boundaries](experiments/stage395/)
- [Stage 396 — Removing barriers between independent decoders](experiments/stage396/)
- [Stage 397 — Calibrating a four-entry dispatch table](experiments/stage397/)
- [Stage 398 — Testing adaptive dispatch on separate prompts](experiments/stage398/)
- [Stage 399 — Sensitivity to charging for CPU time](experiments/stage399/)
- [Stage 400 — Stallable dispatch selector on iCE40](experiments/stage400/)
- [Stage 401 — Learning worker counts under shifting CPU availability](experiments/stage401/)
- [Stage 402 — Exploration period and feedback smoothing replay](experiments/stage402/)
- [Stage 403 — Fixed-point history controller and timing failure](experiments/stage403/)
- [Stage 404 — Transferring history between affinity schedules](experiments/stage404/)
- [Stage 405 — Replicating the update logic across context banks](experiments/stage405/)
- [Stage 406 — How many bits does feedback need?](experiments/stage406/)
- [Stage 407 — Pipelined decisions with delayed feedback](experiments/stage407/)
- [Stage 408 — Transferring time formats to other workloads](experiments/stage408/)
- [Stage 409 — Looking past busy history contexts](experiments/stage409/)
- [Stage 410 — Streaming lookahead queue with context interlocks](experiments/stage410/)
- [Stage 411 — Timing and area of the compacting window](experiments/stage411/)
- [Stage 412 — Queue and 14-bit dispatch controller together](experiments/stage412/)
- [Stage 413 — From issue cycles to estimated wall time](experiments/stage413/)
- [Stage 414 — Predecoding each queued context](experiments/stage414/)
- [Stage 415 — Distributed circular FIFOs with round-robin issue](experiments/stage415/)
- [Stage 416 — Capacity partitioning versus arbitration](experiments/stage416/)
- [Stage 417 — Routing matched-capacity queue organizations](experiments/stage417/)
- [Stage 418 — Distributed issue with 14-bit history updates](experiments/stage418/)
- [Stage 419 — When frequency compensates for bank imbalance](experiments/stage419/)
- [Stage 420 — Shared ingress ahead of private queues](experiments/stage420/)
- [Stage 421 — Routing a shared input and six single-entry banks](experiments/stage421/)
- [Stage 422 — Linked queues drawing from a shared pool](experiments/stage422/)
- [Stage 423 — Keeping one slot free for concurrent replacement](experiments/stage423/)
- [Stage 424 — Inspecting live ownership during queue churn](experiments/stage424/)
- [Stage 425 — Linking the pool to delayed history feedback](experiments/stage425/)
- [Stage 426 — Do fewer blocked cycles offset allocator delay?](experiments/stage426/)
- [Stage 427 — Holding external job time fixed across clock rates](experiments/stage427/)
- [Stage 428 — Sharing FIFO links with a free list](experiments/stage428/)
- [Stage 429 — Lazy initialization of descriptor links](experiments/stage429/)
- [Stage 430 — Checking ownership across interrupted traffic](experiments/stage430/)
- [Stage 431 — Direct slot recycling with a bitmap](experiments/stage431/)
- [Stage 432 — Bit transitions in allocator state](experiments/stage432/)
- [Stage 433 — Suppressing idle Transformer lanes](experiments/stage433/)
- [Stage 434 — Lane work versus native decode latency](experiments/stage434/)
- [Stage 435 — Lane compaction inside parallel inference](experiments/stage435/)
- [Stage 436 — Mapping active masks to source lanes in RTL](experiments/stage436/)
- [Stage 437 — Choosing a kernel before observing any generated token](experiments/stage437/)
- [Stage 438 — Routing a registered consumer of the lane map](experiments/stage438/)
- [Stage 439 — Zero masks in the integer output projection](experiments/stage439/)
- [Stage 440 — Autoregressive amplification of approximate head errors](experiments/stage440/)
- [Stage 441 — Cost of broadcast skips and weight masking](experiments/stage441/)
- [Stage 442 — Certifying a winner after skipping small inputs](experiments/stage442/)
- [Stage 443 — Native certification with exact fallback](experiments/stage443/)
- [Stage 444 — Exact fallback in free-running decoding](experiments/stage444/)
- [Stage 445 — Zero operand isolation in a four-lane head](experiments/stage445/)
- [Stage 446 — Route operand isolation variants](experiments/stage446/)
- [Stage 447 — Exhaustive within-group term ordering](experiments/stage447/)
- [Stage 448 — RTL replay of frozen term schedules](experiments/stage448/)
- [Stage 449 — Route a registered activation selector](experiments/stage449/)
- [Stage 450 — Fit reversible XOR codes to integer head transfers](experiments/stage450/)
- [Stage 451 — Route both endpoints of a coded link](experiments/stage451/)
- [Stage 452 — Self-inverse XOR codes with unchanged references](experiments/stage452/)
- [Stage 453 — Physical cost of self-inverse link codes](experiments/stage453/)
- [Stage 454 — Refit link codes after MAC scheduling](experiments/stage454/)
- [Stage 455 — Route the coded link into the integer head](experiments/stage455/)
- [Stage 456 — Alternate exact scheduling and link coding](experiments/stage456/)
- [Stage 457 — When optimizing the link increases MAC activity](experiments/stage457/)
- [Stage 458 — Optimize input, link and MAC changes together](experiments/stage458/)
- [Stage 459 — Check combined activity against integrated RTL](experiments/stage459/)
- [Stage 460 — Select schedule restarts on calibration alone](experiments/stage460/)
- [Stage 461 — Trace logical registers through HX8K routing](experiments/stage461/)
- [Stage 462 — Schedule by fanout or routed wire count](experiments/stage462/)
- [Stage 463 — Rotate held-out placements for scheduling](experiments/stage463/)
- [Stage 464 — Split high-fanout weight registers after synthesis](experiments/stage464/)
- [Stage 465 — Replay replicated iCE40 primitives](experiments/stage465/)
- [Stage 466 — Transfer a fixed spatial split to fresh placements](experiments/stage466/)
- [Stage 467 — Retrospective selection of register replication](experiments/stage467/)
- [Stage 468 — Fresh placement test of the replication rule](experiments/stage468/)
- [Stage 469 — Clone the critical launch register](experiments/stage469/)
- [Stage 470 — Register signed multiplier partial products](experiments/stage470/)
- [Stage 471 — Exhaustive operand pairs and pipeline bubbles](experiments/stage471/)
- [Stage 472 — Register the parity decoder after splitting multiplication](experiments/stage472/)
- [Stage 473 — Move zero detection ahead of parity decoding](experiments/stage473/)
- [Stage 474 — Lockstep gating under resets and input gaps](experiments/stage474/)
- [Stage 475 — Retest early enables and delay operand isolation](experiments/stage475/)
- [Stage 476 — Account for early-enable switching](experiments/stage476/)
- [Stage 477 — Fold four dot products onto fewer multipliers](experiments/stage477/)
- [Stage 478 — Stationary accumulator banks versus rotating sums](experiments/stage478/)
- [Stage 479 — Measure switching caused by accumulator rotation](experiments/stage479/)
- [Stage 480 — Replay paced and bursty sources through folded RTL](experiments/stage480/)
- [Stage 481 — Hardware FIFO for the folded head](experiments/stage481/)
- [Stage 482 — Route shifts and circular pointers with the MAC](experiments/stage482/)
- [Stage 483 — Synchronous RAM prefetch and implicit framing](experiments/stage483/)
- [Stage 484 — Stress inferred prefetch RAM at gate level](experiments/stage484/)
- [Stage 485 — Increase burst capacity within two RAM blocks](experiments/stage485/)
- [Stage 486 — Check automatically inferred queue storage after mapping](experiments/stage486/)
- [Stage 487 — Reserve capacity and arbitrate two competing producers](experiments/stage487/)
- [Stage 488 — Compact tagged descriptors in RTL](experiments/stage488/)
- [Stage 489 — Route two-flow quota and arbitration logic](experiments/stage489/)
- [Stage 490 — Connect tagged dispatch to a folded head](experiments/stage490/)
- [Stage 491 — Locate the bottleneck after connecting the dispatcher](experiments/stage491/)
- [Stage 492 — Preselect the next flow from opposite queue ends](experiments/stage492/)
- [Stage 493 — Late arrivals and immutable preselection](experiments/stage493/)
- [Stage 494 — Register the next service opportunity](experiments/stage494/)
- [Stage 495 — Hold out three placements for service prediction](experiments/stage495/)
- [Stage 496 — Reset and contention stress for registered scheduling](experiments/stage496/)

## Findings and limitations

- Circuit-inspired decomposition generalizes when the target matches the inductive bias, but fails for unstructured functions and certain noisy targets.
- Shared latent KV and heterogeneous low-rank affine FFNs reduced cache and inference cost in exploratory CPU experiments. These overlap existing research (MLA, compression and hardware-aware architecture search).
- Dynamic routing, LUT activations and bit-serial pruning did not consistently beat optimized dense CPU execution.
- A same-parameter narrow Transformer remains a strong baseline: stage 14 did not establish a quality advantage over it.
- Short technical-text training runs and backend-specific timings do not establish production LLM capabilities. Distinguish logical MACs/cache bytes from physical memory and elapsed time.

## References

- [Differentiable Logic Gate Networks](https://arxiv.org/abs/2210.08277)
- [Logic synthesis meets machine learning](https://arxiv.org/abs/2012.02530)
- [HAT](https://arxiv.org/abs/2005.14187)
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009)
- [LoRA](https://arxiv.org/abs/2106.09685)

No new license has been assigned by this import. Third-party software and corpora remain subject to upstream licenses.
