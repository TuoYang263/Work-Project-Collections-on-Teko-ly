import copy
import json
import unittest
from pathlib import Path
import render_iam as r

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.p=r.render('ami-0123456789abcdef0','subnet-0123456789abcdef0','owner@example.invalid')
    def test_exact_state_scope(self):
        p=self.p['NYCV2CloudRuntimePlan']['Statement'];state=r.BUCKET+'/terraform-state/cloud-runtime/terraform.tfstate'
        self.assertIn(r.allow(['s3:GetObject','s3:PutObject'],state),p)
        self.assertIn(r.allow(['s3:GetObject','s3:PutObject','s3:DeleteObject'],state+'.tflock'),p)
        self.assertNotIn('redshift-serverless',json.dumps(p))
        self.assertNotIn('ec2:RunInstances',json.dumps(p))
    def test_boundary_and_pass_role(self):
        p=self.p['NYCV2CloudRuntimeApplyIAM']['Statement']
        for role,boundary in r.ROLES.items():
            self.assertIn(r.allow('iam:CreateRole',r.ROLE+role,{'StringEquals':{'iam:PermissionsBoundary':r.POLICY+boundary}}),p)
        for forbidden in ('iam:DeleteRolePermissionsBoundary','iam:PutRolePermissionsBoundary','iam:UpdateAssumeRolePolicy','iam:CreatePolicyVersion','iam:CreateAccessKey','iam:*','AdministratorAccess'):
            self.assertNotIn(forbidden,json.dumps(p))
    def test_source_has_no_cloud_admin_or_permanent_journal(self):
        p=self.p['NYCV2EC2SourceBoundary']['Statement']
        for forbidden in ('NYCV2CloudRuntimeDeployRole','dynamodb:CreateTable','ec2:RunInstances','iam:PassRole','terraform-state/cloud-runtime'):
            self.assertNotIn(forbidden,json.dumps(p))
        for role,sessions in r.SESSIONS.items():
            self.assertIn(r.allow('sts:AssumeRole',r.ROLE+role,{'StringEquals':{'sts:RoleSessionName':sessions}}),p)
    def test_ec2_cannot_destroy_or_retag_other_assets(self):
        p=self.p['NYCV2CloudRuntimeApplyEC2']['Statement'];s=json.dumps(p)
        for a in ('ec2:TerminateInstances','ec2:DeleteVolume','ec2:DeleteTags','ec2:AuthorizeSecurityGroupIngress'):
            self.assertNotIn(a,s)
        for x in p:
            if x['Action']=='ec2:CreateTags': self.assertIn('ec2:CreateAction',x['Condition']['StringEquals'])
    def test_guard_does_not_change_legacy(self):
        name='NYCV2TerraformDeployRole';role={'Role':{'Arn':r.ROLE+name,'RoleName':name,'RoleId':'AROAEXAMPLE'}}
        old={'Sid':'MachineCannotCreateOrRetagPermanentJournal','Effect':'Deny','Action':['dynamodb:CreateTable','dynamodb:TagResource'],'Resource':f'arn:aws:dynamodb:{r.REGION}:{r.ACCOUNT}:table/nyc-v2-execution-journal','Condition':{'StringEquals':{'aws:SourceIdentity':'CN=nyc-v2-airflow-worker'}}}
        p={'RoleName':name,'PolicyName':'NYCV2B5DeployAuthorization','PolicyDocument':r.doc([old])}
        before,after=r.extend_b5(p,role)
        self.assertEqual(after['Statement'][:-1],before['Statement']);self.assertEqual(len(before['Statement']),1)
        self.assertEqual(after['Statement'][-1]['Condition']['StringEquals']['aws:userid'],['AROAEXAMPLE:nyc-v2-ec2-deploy','AROAEXAMPLE:nyc-v2-ec2-terraform'])
        p['PolicyDocument']['Statement']=[]
        with self.assertRaises(ValueError):r.extend_b5(p,role)
    def test_trust_extension_only_exact_principal(self):
        n='NYCV2RuntimeRole';src='NYCV2EC2SourceRole'
        orig=r.trust('arn:aws:iam::'+r.ACCOUNT+':user/nyc-v2-dev','old')
        role={'Role':{'RoleName':n,'Arn':r.ROLE+n,'AssumeRolePolicyDocument':orig}}
        source={'Role':{'Arn':r.ROLE+src,'PermissionsBoundary':{'PermissionsBoundaryArn':r.POLICY+r.ROLES[src]},'AssumeRolePolicyDocument':r.doc([{'Effect':'Allow','Principal':{'Service':'ec2.amazonaws.com'},'Action':'sts:AssumeRole'}])}}
        before,after=r.extend_trust(role,source);self.assertEqual(after['Statement'][:-1],before['Statement']);self.assertEqual(after['Statement'][-1]['Principal']['AWS'],r.ROLE+src)
        source['Role']['PermissionsBoundary']['PermissionsBoundaryArn']='invalid'
        with self.assertRaises(ValueError):r.extend_trust(role,source)
    def test_bad_inputs(self):
        for a,b,c in [('ami-*','subnet-12345678','owner@example.invalid'),('ami-12345678','subnet-*','owner@example.invalid'),('ami-12345678','subnet-12345678','*')]:
            with self.assertRaises(ValueError):r.render(a,b,c)
    def test_policy_size(self):
        for name,policy in self.p.items():
            if name!='deploy-trust':self.assertLessEqual(len(json.dumps(policy,separators=(',',':'))),6144)

if __name__=='__main__':unittest.main()
