# Opal's server brain (Oracle Cloud, free)

This runs a bigger brain for Opal (Qwen3 8B) on an Oracle Cloud "Always Free" server. Everything can be done from an iPhone.

The server installs security updates by itself, keeps itself active so Oracle doesn't treat it as idle, and only answers requests that carry your secret key. If it can't be reached, the app falls back to the on-phone brain automatically.

## 1. Sign up

1. Go to **oracle.com/cloud/free** and tap **Start for free**.
2. Pick the home region closest to you, for example **UK South (London)**. You can't change it later.
3. Oracle asks for a bank card to check your identity. Always Free resources are never charged.

## 2. Create the server

1. In the Oracle console, open **Compute → Instances → Create instance**.
2. Name it `opal`.
3. **Image and shape:** tap **Edit**.
   - Image: **Canonical Ubuntu 24.04**.
   - Shape: **Ampere → VM.Standard.A1.Flex**, set **4 OCPUs** and **24 GB** memory. It should be marked "Always Free-eligible".
4. **Networking:** leave the defaults. Make sure **Assign a public IPv4 address** is on.
5. **SSH keys:** choose **No SSH keys**. You won't need them.
6. Tap **Show advanced options → Management → Paste cloud-init script**. Paste the whole of [`oracle-cloud-init.sh`](oracle-cloud-init.sh), then change `change-me-to-a-long-secret` on the `OPAL_KEY` line to your own secret, using letters and numbers only. Keep a copy of the secret.
7. Tap **Create**.

If Oracle says **Out of capacity**, try again later or choose a different availability domain. Free Ampere servers are popular.

## 3. Open the web ports

1. On the instance page, tap the **Subnet** link, then the **Default Security List**.
2. Tap **Add Ingress Rules** and add two rules, each with Source CIDR `0.0.0.0/0`, IP protocol TCP, and destination port `80` for one and `443` for the other.

## 4. Wait, then connect the app

1. Copy the instance's **Public IP address**, for example `141.147.10.20`.
2. Setup takes about 20–30 minutes. When `https://141.147.10.20.sslip.io` (your IP plus `.sslip.io`) opens a chat page, it's ready.
3. In IMPERIAL, open **☰ → Server brain**:
   - Server address: `https://YOUR-IP.sslip.io`
   - Model name: `opal`
   - Access key: your secret
   - Turn on **Use the server brain**.

## Notifications (Cloudflare, free)

[`push-worker.js`](push-worker.js) is a tiny Cloudflare Worker that sends IMPERIAL's notifications on time, even when the app is closed: heads-ups before promises, "how did it go?" afterwards, reminders, habit check-ins, the debrief nudge, arrival reminders and (optionally) background checks on what Opal is watching for. The steps are in the app under **Settings › Notifications**.
