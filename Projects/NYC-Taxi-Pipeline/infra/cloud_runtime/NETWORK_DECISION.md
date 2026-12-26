# C4 fixed delivery egress — approved design increment, 2026-12-26

The owner approved a single regional Elastic IP and a revised EUR 25/month
total operating-cost **target** including VAT and the existing Hetzner VPS.
This supersedes only the no-EIP default and previous cost target in the
C4 decision/roadmap. This is not authorization to apply, cut over, enable
schedules, or execute a paid refresh. All other C4 acceptance gates remain.

## Evidence and rationale

The existing Hetzner Cloud Firewall restricts TCP 22 to an operator IP;
the VPS uses key authentication with root/password SSH disabled. An
automatically assigned EC2 public IPv4 can change on each stop/start.
A single fixed egress IP supports an additional exact /32 without
opening SSH globally or handing a Hetzner API token to the runtime.
The EC2 security group still has no ingress and the SSH destination is
the existing reviewed VPS /32 and port. Existing data publication,
Airflow, identity, state and watchdog contracts remain unchanged.

An EIP is billed even when EC2 is stopped. Reviewed Frankfurt list
prices: USD 0.27772/instance-hour; gp3 USD 0.0952/GiB-month;
public IPv4 USD 0.005/hour. For 30 days and 40 GiB: USD 3.60 EIP +
USD 3.808 EBS + EC2 hours. At 9 hours, historical USD/EUR 0.86 and VAT
25.5%, plus historical VPS EUR 7.52, about EUR 18.21 before all other
AWS costs. These are assumptions, not a guaranteed bill or spend cap.
Continue cost monitoring and obtain separate paid-run approval.

## Implementation and gates

- One Terraform-owned EIP/association, tagged for the persistent runtime,
  no ephemeral public IPv4, no NAT gateway or new ingress. Both resources
  have prevent_destroy; retirement is a separately reviewed operation.
- Keep existing runtime_identity output unchanged. Use
  runtime_delivery_network and actual EC2/DescribeAddresses readback to
  verify the precise instance, allocation, association and public IPv4.
- Extend only the human Plan policy with regional DescribeAddressesAttribute
  (required by the locked provider) and the temporary Apply EC2 policy
  with tagged allocation, tag-on-create and scoped association. Neither
  runtime nor watcher can allocate/associate/release addresses.
- Provider 6.73.0's association implementation uses GetOk on the Boolean
  allow_reassociation; false may be omitted from the API request. Do not
  treat the Terraform flag as an API-enforced security boundary. Require
  fresh unique allocation/instance, no prior matching resources, reviewed
  saved plan, actual post-apply association readback and temporary Apply
  permission removal. No routine reassociation, disassociation or address
  release is granted.
- Retain the previous verified runtime bundle only if runtime image inputs,
  host files and Redshift module are unchanged; record infrastructure revision
  separately from runtime manifest source revision. Do not relabel old bytes.
- Before apply ensure free EIP quota, Lambda unreserved concurrency at least
  101, Plan permission update reviewed/applied, scoped Apply policy simulation,
  actual price/budget review, no drift and new owner-approved saved plan.
  Previous 27-add plan is superseded. No paid apply occurs by patching.
- Before production admission add only the actual new EIP /32 to the
  existing Hetzner firewall (preserve operator allowlist), verify host key,
  restricted delivery identity and actual read-only VPS observation from
  the worker. Confirm stop/start preserves EIP and firewall access during
  C4 acceptance. Do not open SSH globally or change application deployment.
- Partial apply: do not retry blindly, destroy or force-detach. Identify
  any owned instance and allocation from state/tags and actual readback;
  safely stop running host and keep schedules disabled; monitor EIP/EBS
  charges; separately approve cleanup/recovery (including removing firewall
  rule before releasing EIP). No production data writes before fencing.

Evidence at change: previous Runtime 4110f730939f01d3f9ac7781bf77c71c5fa9d082,
run 51968208720; earlier 27-add plan verified but not applied. Lambda quota
increase submitted, actual approval still pending. No new resource creation
or live acceptance is claimed by this document.
