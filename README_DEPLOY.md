# Автоматичний запуск на GitHub (4 кроки)

1. **Завантажте файли у ваш репозиторій:**
   - `value_enhancer.py` (у корінь)
   - `index.html` (у корінь — це веб-додаток BetValue)
   - `.github/workflows/daily_picks.yml` (папка `.github/workflows/`)

2. **Додайте секретні ключі на GitHub:**
   - Відкрийте репозиторій → **Settings → Secrets and variables → Actions → New repository secret**.
   - Додайте 3 секрети:
     - `ODDS_API_KEY`
     - `API_FOOTBALL_KEY`
     - `FOOTBALLDATA_KEY`

3. **Увімкніть публікацію веб-додатку (GitHub Pages):**
   - Перейдіть у **Settings → Pages**.
   - У **Source** оберіть **Deploy from a branch**, гілка `main`, папка `/ (root)` → **Save**.

4. **Перевірте перший запуск:**
   - Перейдіть у вкладку **Actions → Daily Football Value Picks → Run workflow**.
   - Після завершення з’явиться файл `daily_picks.json`, і ваш сайт на GitHub Pages автоматично підтягне свіжі прогнози!
