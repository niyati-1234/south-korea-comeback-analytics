# South Korea Comeback Momentum Analytics

## Project files
- `South_Korea_Comeback_Analysis.ipynb` — full notebook workflow.
- `streamlit_app.py` — interactive dashboard.
- `Atlantic_South_Korea.csv` — source dataset supplied for this project.
- `requirements.txt` — dependencies.

## Run locally
1. Install Python 3.10+.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended).
4. Install packages:
   `pip install -r requirements.txt`
5. Open the notebook:
   `jupyter notebook South_Korea_Comeback_Analysis.ipynb`
6. Run the dashboard:
   `streamlit run streamlit_app.py`

## Deploy with Streamlit Community Cloud
1. Create a GitHub repository and upload all four project files.
2. Open Streamlit Community Cloud and connect the repository.
3. Select `streamlit_app.py` as the app's main file.
4. Deploy. The app reads `Atlantic_South_Korea.csv` from the same repository folder.
5. If you update the CSV or app, commit and push the changes to GitHub; Streamlit Cloud will rebuild the app.

## Analytical definitions and limitations
- A chart stint is a continuous run of appearances on consecutive observed playlist dates.
- A re-entry occurs when a song returns after at least one observed playlist date where it was absent.
- Rank jump = previous stint final observed rank minus new entry rank; positive means improvement.
- Rank recovery speed = rank jump divided by days absent (minimum denominator one).
- Popularity change = current entry popularity minus previous stint final observed popularity popularity.
- Peak rank is the best observed rank during the first seven calendar days of a stint.
- Retention days counts observed playlist dates in that stint.
- Album comeback advantage index = mean album-track momentum minus mean single momentum.
- Momentum score is a relative min-max composite of rank jump and popularity change among re-entry events.
- Fandom intensity proxy weights re-entry frequency (45%), average momentum (35%), and average retention (20%), each percentile-ranked across songs.

The data does not include direct fan engagement, campaign exposure, social activity, or event calendars. Do not claim that fandom activity caused a re-entry. Treat results as descriptive playlist analytics.
