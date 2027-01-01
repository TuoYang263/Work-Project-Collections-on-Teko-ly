# C4 deployment IAM reconciliation

Offline candidate generation only. No AWS calls are made by `render_iam.py`.
Do not attach generated Apply policies for routine operations. Review generated
documents and obtain separate approval before any IAM mutation.

## Deployment record (2026-12-30 through 2027-01-01)

- Cloud runtime infrastructure: 29 managed resources created; EC2 stopped;
  wake schedule, watchdog rule and alarm actions disabled before migration.
  This is infrastructure provisioning evidence, not production cutover.
- Readback on 2027-01-01: only NYCV2CloudRuntimePlan v4 attached to the C4
  deploy role. ApplyEC2, ApplyIAM and ApplyWatchdog v1 exist but are detached.
- Generator includes scoped EIP allocation/association, the EC2
  DescribeAddressesAttribute read, SNS GetSubscriptionAttributes on the exact
  topic, and Lambda ListVersionsByFunction/GetFunctionCodeSigningConfig on
  the exact watchdog. The four policy documents match that readback exactly
  after replacing the private SNS endpoint with a test address.
- Do not broadly grant ModifyInstanceAttribute. During the initial deployment
  the provider needed the shutdown-behavior change; a separately authorized,
  exact-instance administrative repair set it to stop and verified termination
  protection. Future creation may need a separately reviewed repair.
- During Lambda recovery, requests initially failed even with the reviewed
  policy attached; after a bounded wait and scope simulation, completion
  succeeded. This is consistent with IAM propagation, not proof of cause.
- EIP association exposes a provider readback difference in
  associate_public_ip_address; the approved narrow lifecycle ignore retains
  the launch value false and prevent_destroy. EIP identity/association are
  separately verified; no general drift suppression.
- The policies preserve established state/lock access; Plan is not literally
  a read-only IAM policy, but the verification workflow invokes only plan,
  state pull and read APIs, not apply or IAM mutations.
- Retain exact runtime release and its manifest; no ETL, Redshift creation,
  schedule enablement, Lambda invocation or writer migration in this check.
- SNS confirmation and C4-C single-writer/data migration, followed by C4-D
  offline-workstation runtime acceptance, remain separate checks.

## Reproduce candidate regression

From this directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v
```

Generate offline documents with exact reviewed AMI, subnet and alert endpoint.
The output directory must not already exist. Keep generated policies and
actual endpoint private; do not commit generated JSON or credentials.
See `python3 render_iam.py policies --help`. Trust-delta generation is solely
for a reviewed initial setup, not for replaying already-installed trust.
