"""Regression locks from the 2027-01-01 deployed policy readback.

Only the SNS endpoint is replaced by owner@example.invalid. These hashes fix
document contents, not attachment status, current live authorization or AWS
policy simulator results.
"""
import hashlib
import json
import unittest
import render_iam as r

GOLDEN = {
    "NYCV2CloudRuntimePlan": "7ce48aeb445a88412de409a136422a2ad99da4ba958eb84268f4b74e2063afe8",
    "NYCV2CloudRuntimeApplyEC2": "7e6a2b06107313d4df00aa21113b60cee01b69aade946bae57cab3e1011cdeb7",
    "NYCV2CloudRuntimeApplyIAM": "d6bdb340de7c2541ff35581dd8d804aafd3731f879fe5c168d6962cf6be764ba",
    "NYCV2CloudRuntimeApplyWatchdog": "eb697e2c544fe8680481657a00bf44820702700d2dd1f15748c21807a42634b7",
}

class DeployedPolicies(unittest.TestCase):
    def setUp(self):
        self.p = r.render("ami-03f1fcf068bb5e8ca", "subnet-0c8d8304d02a9eceb", "owner@example.invalid")

    def test_exact_deployed_documents(self):
        for name, digest in GOLDEN.items():
            with self.subTest(name=name):
                actual = hashlib.sha256(json.dumps(self.p[name], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                self.assertEqual(actual, digest)

    def test_lambda_and_subscription_reads_are_scoped(self):
        statements = self.p["NYCV2CloudRuntimePlan"]["Statement"]
        for action, resource in [
            ("lambda:ListVersionsByFunction", r.LAMBDA),
            ("lambda:GetFunctionCodeSigningConfig", r.LAMBDA),
            ("sns:GetSubscriptionAttributes", r.TOPIC),
        ]:
            matches = [s for s in statements if action in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["Resource"], resource)

    def test_eip_allocation_and_association_are_scoped(self):
        statements = self.p["NYCV2CloudRuntimeApplyEC2"]["Statement"]
        tag = {**r.REQUEST_TAG, "aws:RequestTag/Name": "nyc-v2-runtime-eip", "aws:RequestedRegion": r.REGION}
        self.assertIn(r.allow("ec2:AllocateAddress", r.EC2+"elastic-ip/*", {"StringEquals":tag}), statements)
        self.assertIn(r.allow("ec2:CreateTags", r.EC2+"elastic-ip/*", {"StringEquals":{**tag,"ec2:CreateAction":"AllocateAddress"}}), statements)
        for kind,name in [("elastic-ip","nyc-v2-runtime-eip"),("instance","nyc-v2-runtime")]:
            self.assertIn(r.allow("ec2:AssociateAddress", r.EC2+kind+"/*", {"StringEquals":{**r.OWN["StringEquals"], "aws:ResourceTag/Name":name}}), statements)
        for name,doc in self.p.items():
            if name != "NYCV2CloudRuntimeApplyEC2":
                self.assertNotIn("ec2:AllocateAddress", json.dumps(doc))
                self.assertNotIn("ec2:AssociateAddress", json.dumps(doc))

    def test_no_new_dangerous_mutations(self):
        encoded = json.dumps(self.p)
        for action in ("ec2:ModifyInstanceAttribute", "ec2:TerminateInstances", "ec2:ReleaseAddress", "ec2:DisassociateAddress", "ec2:ModifyAddressAttribute", "ec2:AuthorizeSecurityGroupIngress", "ec2:CreateNatGateway", "ec2:CreateInternetGateway"):
            self.assertNotIn(action, encoded)

if __name__ == "__main__":
    unittest.main()
