Store dashboard and terminal screenshots in this folder so Flask can render them.

Examples:
- `static/captures/dashboard_overview.png`
- `static/captures/ips_syn_block_terminal.png`

Then register them with:
`python register_capture.py --file static/captures/ips_syn_block_terminal.png --title "IPS blocked SYN flood" --component IPS --kind terminal --phase ATTACK_SYN`
