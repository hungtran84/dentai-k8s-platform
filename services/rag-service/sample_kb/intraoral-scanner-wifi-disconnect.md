---
doc_id: kb-scanner-wifi-disconnect
title: Intraoral Scanner Wi-Fi Disconnects During Scanning
product: intraoral-scanner
lang: en
doc_type: troubleshooting
source_url: https://example.com/dentai/kb/scanner-wifi-disconnect
---
# Intraoral Scanner Wi-Fi Disconnects During Scanning

## Symptoms

The scanning application on the tablet reports that the wireless intraoral scanner lost its connection in the middle of an acquisition. The live scan view freezes and a reconnect prompt appears.

## Is scan data lost?

No. Acquired scan data is written continuously to local storage on the tablet while scanning. After the connection is restored, the case reopens with the data captured up to the moment of the disconnect, and scanning can continue from that point.

## Reconnect steps

1. Keep the scanner in its cradle or hold it still; do not power it off.
2. On the tablet, open the wireless settings and confirm the scanner's dedicated Wi-Fi network is selected.
3. If the network is missing, power-cycle the scanner with its power button and wait about 30 seconds.
4. Return to the scanning application and select **Reconnect**. The application resumes from the last saved frame.

## Preventing disconnects

- Keep the tablet within about 3 meters of the scanner and avoid placing metal trays between them.
- Prefer the 5 GHz band of the dedicated scanner network to reduce interference from clinic Wi-Fi.
- Install pending scanner firmware and scanning application updates during scheduled maintenance windows.
