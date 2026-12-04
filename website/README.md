# CNNbuddy public website

This is a small static website for Vercel. No framework build or database is needed.

## Publish on Vercel

1. Import this GitHub repository into Vercel.
2. Set the project root to the repository root. `vercel.json` serves the `website/` folder.
3. Deploy, then use the Vercel-provided address or connect a domain you own.
4. The download panel checks the public GitHub Releases page and shows the installer only after a release includes `CNNbuddy-Setup.exe`.

To preview it from the repo folder, run `python -m http.server 4173 --directory website` and open `http://localhost:4173`. The live download check needs internet access.

## Google search

The page includes a title, summary, search indexing instructions, and software listing details. Search engines can only list the deployed public address. After deploying, add that exact address in Google Search Console, verify ownership as Google requests, and submit a sitemap if/when one is published for the chosen domain. It can take time for Google to crawl and show new pages; no website can guarantee a search position.

## Installer link

A tag such as `v1.10.0` runs the Windows build workflow. The tag must match `desktop/package.json`'s version. If the package builds and passes the included startup check, the workflow creates a GitHub Release containing a versioned installer and the stable `CNNbuddy-Setup.exe` link used by this site.
