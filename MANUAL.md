# Arsenal Super League: Chaos Manager v2 (Lab 2.2)

## How to Run
1. Activate your `nlp_lab` conda environment (`conda activate nlp_lab`).
2. Unzip `arsenal_super_league_v2.zip` and `cd arsenal_super_league`.
3. Run:
   ```bash
   python arsenal_super_league.py
   ```
4. Enter your OpenAI API key, choose **English** or **繁體中文 (Traditional Chinese)**, and pick a save slot (`1`–`4`).
5. Finish all 7 matchdays (or get sacked after 4 losses) to generate `state/save_1.json` and `output/summary_1.txt`.

## What's New in v2
- **8 Clubs, 7 Matchdays**: Proper round-robin schedule—every club plays all 7 rivals with zero byes.
- **Bilingual (English / 繁體中文)**: Full Traditional Chinese mode with Taiwan football fan nicknames (`兵工廠`, `C羅`, `B費`, `小熊`, `魔笛`, `水爺`, `伊布`, etc.).
- **Grouped Lineup UI & Emojis**: Players grouped into `🧤 GK`, `🛡️ DEF`, `⚙️ MID`, `⚔️ FWD` with status badges.
- **Enter-Spam Safe**: Pressing Enter keeps your exact XI, gives no special tactic, and skips transfers.
- **5-Player Transfer Market + AI-vs-AI Deals**: Browse 5 listed players each matchday and bargain with their club, while rival clubs also make deals using a live league context snapshot.
- **Coach Arteta Advisor**: Recommends lineup swaps, tactics, and transfer targets in plain language.
- **Tactical Grader + Post-Game Analysis**: Grades your XI + tactic before simulating highlights, preventing 0-0 draw streaks and explaining what worked or backfired.
