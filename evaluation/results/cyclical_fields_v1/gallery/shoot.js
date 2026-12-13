const { chromium } = require('playwright');
const shots = require(process.argv[2]);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 760, height: 480 }, deviceScaleFactor: 2 });
  for (const s of shots) {
    await page.setViewportSize({ width: 760, height: s.height });
    await page.goto('file://' + s.html);
    await page.addStyleTag({ content: 'body{margin:0;background:#000}' });
    await page.waitForSelector('.main-svg');
    await page.waitForTimeout(300);
    await page.screenshot({ path: s.png });
    console.log('shot', s.png);
  }
  await browser.close();
})();
