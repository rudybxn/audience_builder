# Trending tuning evidence (before / after)

Reproduce with `python -m eval.gen_tuning_evidence`. Runs against the pinned week **2026-07-17** using the on-disk `.cache/` (no live calls).

Wikipedia's `top` endpoint returns *most-viewed*, not *trending*. Trending is **velocity** (this week vs. a trailing baseline), which we compute in `engine/trending.py`. The two lists below make the difference concrete: the naive most-viewed ranking vs. the velocity-aware one the pipeline ships.

## BEFORE — raw most-viewed (no velocity)

The weekly `top` union, noise-filtered, ranked by **raw week views**. This is the naive approach — it rewards whatever is simply popular.

| # | week views | topic |
|--:|--:|:--|
| 1 | 4,380,657 | Lindsey Graham |
| 2 | 3,529,713 | Sam Neill |
| 3 | 2,864,199 | The Odyssey (2026 film) |
| 4 | 2,558,469 | Jude Bellingham |
| 5 | 2,525,740 | 2026 FIFA World Cup |
| 6 | 2,152,737 | Erling Haaland |
| 7 | 1,919,929 | Lionel Messi |
| 8 | 1,661,870 | Lamine Yamal |
| 9 | 1,540,207 | List of FIFA World Cup finals |
| 10 | 1,406,635 | Ann Widdecombe |
| 11 | 1,283,467 | FIFA World Cup |
| 12 | 1,187,619 | Jannik Sinner |
| 13 | 1,056,898 | Mitch McConnell |
| 14 | 1,035,527 | Jayden Adams |
| 15 | 957,498 | Kylian Mbappé |
| 16 | 925,632 | Obsession (2025 film) |
| 17 | 925,631 | Falkland Islands |
| 18 | 925,282 | Falklands War |
| 19 | 879,601 | Conor McGregor |
| 20 | 857,735 | Sonam Wangchuk |

## AFTER — velocity-aware trending  (`V_FLOOR=50,000`, `R_MIN=2.5`)

Same pool, gated on volume **and** velocity, ranked by `score = log(week_views) * log(spike)`. survivors gated: **80**  ·  net-new: **10**  ·  dropped by noise filter: **38**

| # | score | spike | week views | topic |
|--:|--:|--:|--:|:--|
| 1 | 91.2 | x389.4 | 4,380,657 | Lindsey Graham |
| 2 | 85.3 | x472.1 | 1,035,527 | Jayden Adams |
| 3 | 76.4 | x158.8 | 3,529,713 | Sam Neill |
| 4 | 71.1 | x190.6 | 761,407 | S. Janaki |
| 5 | 66.7 | x200.1 | 292,976 | Dermot Murnaghan |
| 6 | 57.0 | x124.9 | 135,610 | Laura Tingle |
| 7 | 56.4 | x78.2 | 413,982 | Vinod Khosla |
| 8 | 55.1 | x102.4 | 147,517 | Anthony Ippolito |
| 9 | 54.6 | x76.5 | 292,829 | Brenda Fricker |
| 10 | 53.6 | x86.3 | 166,817 | Hal Williams |
| 11 | 53.5 | x54.2 | 665,812 | Argentina–England football rivalry |
| 12 | 53.1 | x97.3 | 109,528 | Lisa Harrow |
| 13 | 49.7 | x81.0 | 80,976 | 2026 Canadian wildfires |
| 14 | 49.5 | x36.8 | 925,631 | Falkland Islands |
| 15 | 48.0 | x50.9 | 201,192 | I Play Rocky |
| 16 | 47.9 | x33.3 | 857,735 | Sonam Wangchuk |
| 17 | 47.6 | x50.9 | 183,149 | Jordan Walker (baseball) |
| 18 | 46.4 | x40.7 | 277,137 | Hamad bin Khalifa Al Thani |
| 19 | 45.9 | x49.4 | 128,757 | Henry McMaster |
| 20 | 45.3 | x61.1 | 61,058 | Taylor Farms |

## Read-out

In BEFORE, the biggest raw-volume pages float to the top regardless of whether interest actually *moved* this week. AFTER folds the spike ratio into the score, so a medium-volume page with a sharp spike (a genuine emerging trend) can outrank a bigger but flatter page, and pure-volume pages with weak velocity are demoted. That reordering — plus the `V_FLOOR` / `R_MIN` gates — is where the list turns into something a marketer would call *trending* rather than merely *popular*. `V_FLOOR=50k / R_MIN=2.5` is the shipped default in `config.py`.
