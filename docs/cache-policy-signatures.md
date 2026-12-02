# Public cache/fetch signatures — 1.4.1.dev3

```python
core.cachePolicy(*, useCache=None, writeCache=None)
core.queryToCache(cacheKey, fn, args=(), kwargs=None, maxAttempts=3, tolerant=False, delay=0.05, *, useCache=None, writeCache=None)
core.walkChatNet(G, fxStore=None, varStore=None, verbosity=1, runAsync=False, numWorkers=4, tolerant=False, timeout=None, *, chatNets=None, observer=None, control=None, useCache=None, writeCache=None)
core.walkChatNetAsync(G, fxStore=None, varStore=None, verbosity=1, numWorkers=4, tolerant=False, timeout=None, *, chatNets=None, observer=None, control=None, useCache=None, writeCache=None)
core.processNodeStep(currentNode, G, chatVars, fxStore, verbosity, timeout=None, *, useCache=None, writeCache=None)
core.askChatQuestion(prompt, persona, model=None, autoformatPersona=None, tokens=2000, temperature=None, seed=None, extra_params=None, timeout=None, *, max_retries=None, require_complete=False, useCache=None, writeCache=None)
core.getChatContent(messages, tokens, modelName, temperature=None, seed=None, timeout=None, extra_params=None, *, max_retries=None, require_complete=False, useCache=None, writeCache=None)
core.translateOne(text, *, useCache=None, writeCache=None)
core.autoTranslate(dfIn, column, targetLanguage='en', model='gemma4:26b', *, useCache=None, writeCache=None)
core.getYN(text, *, useCache=None, writeCache=None)
core.evaluateAnswer(question, response, *, useCache=None, writeCache=None)
core.evaluateAuthor(response, *, useCache=None, writeCache=None)
core.getColor(text, *, useCache=None, writeCache=None)
core.cacheGeocode(locText, *, useCache=None, writeCache=None)
core.scrapePage(url, *, maxDownloadBytes=None, respect_robots_txt=True, useCache=None, writeCache=None)
core.cachePage(url, maxLen=100000, *, maxDownloadBytes=None, respect_robots_txt=True, useCache=None, writeCache=None)
core.cacheGet(queryHash)
core.cacheSet(queryHash, query, result)
core.loadModelRoutes(csvPath='config/model_routes.csv')
scrapertools.scrapePageText(url: str, maxLen: int = 100000, *, maxDownloadBytes=None, respect_robots_txt: bool = True) -> str
scrapertools.fetchPage(url, *, respect_robots_txt=True, maxDownloadBytes=None, before_request=None, after_response=None)
scrapertools.checkRobots(url, *, before_request=None)
gsheetconnector.getGAlerts(alertsDf, *, respect_robots_txt=True, useCache=None, writeCache=None)
```

Policy keywords default to None (inherit). Core global defaults remain True/True. Existing positional parameters are retained. Cache flags control caching, not explicit exports or workbench recording.
