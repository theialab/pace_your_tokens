# Supplementary page

A self-contained web page: `index.html` plus its fonts, scripts and videos in this folder. It needs no build step and no internet connection.

## Open it in a browser

Double-clicking `index.html` (a `file://` address) works.

Or serve this folder with any static web server and open the printed address. With Python:

```sh
cd page
python3 -m http.server 8000
```

Then open <http://localhost:8000/> in a browser.

