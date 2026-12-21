# EZ invest

Tactische S&P 500-allocatie met de methodes uit Financial Services Analytics (UGent).
Het dashboard wordt elke werkdag automatisch bijgewerkt via GitHub Actions.

## Inhoud
- `ez_invest.py`: het programma. Het maakt maanddata, backtest alle modellen met een expanding window, doet de dagelijkse check en schrijft `results.json` en `dashboard.html`.
- `sp500_dataset.csv`: de dataset. Dagelijkse S&P 500 (^GSPC: open, high, low, close, volume), 3-maands T-bill in % (^IRX), VIX en 10-jaarsrente in % (DGS10, FRED), van 2 januari 2009 tot de laatste handelsdag. 2009 is enkel opwarmperiode voor de SMA10 en het momentum; de modellen gebruiken data vanaf januari 2010.
- `dashboard_template.html`: de opmaak van het dashboard (groen-wit). `chart.umd.min.js` is Chart.js en wordt ingebouwd, zodat het dashboard ook offline werkt.
- `dashboard.html`: het resultaat. Open het in je browser.
- `.github/workflows/update.yml`: de dagelijkse automatische update.

## Gebruik op je eigen computer
```
pip install -r requirements.txt
python3 ez_invest.py              # draait alles op de bestaande dataset (ongeveer 1 seconde)
python3 ez_invest.py --update     # haalt eerst de nieuwste koersen op en draait dan alles opnieuw
```

## Automatische dagelijkse update (GitHub)
1. Zet deze map in een **publieke** GitHub-repository. GitHub Pages is gratis voor publieke repositories.
2. Ga in de repository naar **Settings → Pages** en kies bij *Source* voor **GitHub Actions**.
3. Ga naar **Actions → Dagelijkse update EZ invest → Run workflow** voor een eerste update.
4. Daarna draait de update elke werkdag om 22:45 (Belgische wintertijd; 23:45 in de zomer), na het sluiten van Wall Street. Het dashboard staat op `https://<jouw-gebruikersnaam>.github.io/<repository>/`.

## Modellen
Buy-and-hold, historisch gemiddelde, AR(1), ARX met volatiliteit, ARX met alle predictors, logit-GLM (cutoff 0,5), logit-GLM met alle predictors, Faber-regel (m = 1), Faber met grid search op m (0,80 tot 1,20, criterium Sharpe ratio, enkel op het verleden) en twee meerderheidsstemmen van 5 modellen (basis en uitgebreid).

De extra predictors zijn VIX, de term spread (10 jaar min 3 maanden), momentum 12-1 en de verandering van de T-bill-rente. Ze worden allemaal gemeten op het einde van maand t.

De positie is 100% S&P 500 bij een koopsignaal en anders 100% T-bills. Het officiële signaal wordt één keer per maand vastgelegd. De dagelijkse check toont of een signaal dreigt te kantelen als de maand vandaag zou eindigen.

Dit is een studieproject en geen beleggingsadvies. Er zijn geen transactiekosten meegerekend, en het gaat om een prijsindex zonder dividenden.
