//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2026 QMCPACK developers.
//
// File developed by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//
// File created by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//////////////////////////////////////////////////////////////////////////////////////

#include "QMCWaveFunctions/Fermion/MultiSlaterDetBase.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <utility>

#include "QMCWaveFunctions/RotatedSPOs.h"
#include "ResourceCollection.h"

namespace qmcplusplus
{
MultiSlaterDetBase::MultiSlaterDetBase(const std::string& obj_name, std::vector<std::unique_ptr<SPOSet>>&& sposets)
    : OptimizableObject(obj_name), sposets_(std::move(sposets))
{}

MultiSlaterDetBase::~MultiSlaterDetBase() = default;

bool MultiSlaterDetBase::isOptimizable() const
{
  return CI_Optimizable ||
      std::any_of(sposets_.begin(), sposets_.end(), [](const auto& phi) { return phi->isOptimizable(); });
}

void MultiSlaterDetBase::extractOptimizableObjectRefs(UniqueOptObjRefs& opt_obj_refs)
{
  opt_obj_refs.push_back(*this);
  for (const auto& sposet : sposets_)
    sposet->extractOptimizableObjectRefs(opt_obj_refs);
}

void MultiSlaterDetBase::checkOutVariables(const OptVariables& active)
{
  checkOutCIVariables(active);
  for (const auto& sposet : sposets_)
    if (sposet->isOptimizable())
      sposet->checkOutVariables(active);
}

const std::vector<WaveFunctionComponent::ValueType>& MultiSlaterDetBase::getLinearExpansionCoefs() const
{
  assert(!csf_data_);
  return *C;
}

void MultiSlaterDetBase::checkInVariablesExclusive(OptVariables& active)
{
  if (CI_Optimizable && myVars && myVars->size())
  {
    myVars->setIndexDefault();
    active.insertFrom(*myVars);
  }
}

void MultiSlaterDetBase::resetParametersExclusive(const OptVariables& active)
{
  if (!CI_Optimizable || !myVars)
    return;

  if (csf_data_)
  {
    ValueType* restrict CSFcoeff_p = csf_data_->coeffs.data();
    for (size_t i = 0; i < csf_data_->coeffs.size() - 1; ++i)
    {
      const int loc = myVars->where(i);
      if (loc >= 0)
        CSFcoeff_p[i + 1] = (*myVars)[i] = active[loc];
    }
    size_t cnt                              = 0;
    ValueType* restrict C_p                 = C->data();
    const RealType* restrict CSFexpansion_p = csf_data_->expansion.data();
    for (size_t i = 0; i < csf_data_->dets_per_csf.size(); ++i)
      for (size_t k = 0; k < csf_data_->dets_per_csf[i]; ++k)
      {
        C_p[cnt] = CSFcoeff_p[i] * CSFexpansion_p[cnt];
        ++cnt;
      }
  }
  else
  {
    ValueType* restrict C_p = C->data();
    for (size_t i = 0; i < C->size() - 1; ++i)
    {
      const int loc = myVars->where(i);
      if (loc >= 0)
        C_p[i + 1] = (*myVars)[i] = active[loc];
    }
  }
}

void MultiSlaterDetBase::initializeCI(std::shared_ptr<const std::vector<std::vector<size_t>>> C2node_in,
                                      std::shared_ptr<std::vector<ValueType>> C_in,
                                      std::shared_ptr<OptVariables> myVars_in,
                                      std::shared_ptr<CSFData> csf_data_in,
                                      bool ci_optimizable)
{
  C2node         = std::move(C2node_in);
  C              = std::move(C_in);
  myVars         = std::move(myVars_in);
  csf_data_      = std::move(csf_data_in);
  CI_Optimizable = ci_optimizable;
}

void MultiSlaterDetBase::copyCIStateFrom(const MultiSlaterDetBase& other)
{
  C2node         = other.C2node;
  C              = other.C;
  myVars         = other.myVars;
  csf_data_      = other.csf_data_;
  CI_Optimizable = other.CI_Optimizable;
}

void MultiSlaterDetBase::checkOutCIVariables(const OptVariables& active)
{
  if (CI_Optimizable && myVars)
    myVars->getIndex(active);
}

bool MultiSlaterDetBase::hasActiveCIVars() const
{
  if (!CI_Optimizable || !myVars)
    return false;
  for (int k = 0; k < myVars->size(); ++k)
    if (myVars->where(k) >= 0)
      return true;
  return false;
}

std::vector<std::unique_ptr<SPOSet>> MultiSlaterDetBase::cloneSPOSets() const
{
  std::vector<std::unique_ptr<SPOSet>> sposet_clones;
  sposet_clones.reserve(sposets_.size());
  for (const auto& phi : sposets_)
    sposet_clones.emplace_back(phi->makeClone());
  return sposet_clones;
}

size_t MultiSlaterDetBase::getSPOSetIndex(const SPOSet& phi) const
{
  auto it = std::find_if(sposets_.begin(), sposets_.end(),
                         [&](const std::unique_ptr<SPOSet>& sposet) { return sposet.get() == &phi; });
  if (it == sposets_.end())
    throw std::runtime_error(
        "Bug! The sposet of a multi-Dirac determinant doesn't reference sposets owned by MultiSlaterDetBase.");
  return static_cast<size_t>(std::distance(sposets_.begin(), it));
}

void MultiSlaterDetBase::buildRotatedSPOOptVariables(const std::vector<std::vector<bool>>& active_rot_pairs_per_spo)
{
  assert(active_rot_pairs_per_spo.size() == sposets_.size());
#ifndef QMC_COMPLEX
  for (size_t spo_idx = 0; spo_idx < sposets_.size(); ++spo_idx)
  {
    auto* rot_spo = dynamic_cast<RotatedSPOs*>(sposets_[spo_idx].get());
    if (!rot_spo)
      continue;

    const size_t nmo   = rot_spo->getOrbitalSetSize();
    const auto& active = active_rot_pairs_per_spo[spo_idx];
    assert(active.size() == nmo * (nmo - 1) / 2);

    std::vector<std::pair<int, int>> m_act_rot_inds;
    std::vector<std::pair<int, int>> other_rot_inds;
    size_t pair_idx = 0;
    for (size_t i = 0; i < nmo; ++i)
      for (size_t j = i + 1; j < nmo; ++j, ++pair_idx)
      {
        if (active[pair_idx])
          m_act_rot_inds.emplace_back(static_cast<int>(i), static_cast<int>(j));
        else
          other_rot_inds.emplace_back(static_cast<int>(i), static_cast<int>(j));
      }

    std::vector<std::pair<int, int>> full_rot_inds = m_act_rot_inds;
    full_rot_inds.insert(full_rot_inds.end(), other_rot_inds.begin(), other_rot_inds.end());
    rot_spo->buildOptVariables(m_act_rot_inds, full_rot_inds);
  }
#endif
}

void MultiSlaterDetBase::createSPOResources(ResourceCollection& collection) const
{
  for (const auto& sposet : sposets_)
    sposet->createResource(collection);
}

void MultiSlaterDetBase::acquireSPOResources(ResourceCollection& collection,
                                             const RefVectorWithLeader<WaveFunctionComponent>& wfc_list) const
{
  auto& msd_leader = wfc_list.getCastedLeader<MultiSlaterDetBase>();
  for (size_t i = 0; i < sposets_.size(); ++i)
  {
    auto& phi_leader = *msd_leader.sposets_[i];
    RefVectorWithLeader<SPOSet> phi_list(phi_leader);
    phi_list.reserve(wfc_list.size());
    for (WaveFunctionComponent& wfc : wfc_list)
    {
      auto& msd = static_cast<MultiSlaterDetBase&>(wfc);
      phi_list.push_back(*msd.sposets_[i]);
    }
    phi_leader.acquireResource(collection, phi_list);
  }
}

void MultiSlaterDetBase::releaseSPOResources(ResourceCollection& collection,
                                             const RefVectorWithLeader<WaveFunctionComponent>& wfc_list) const
{
  auto& msd_leader = wfc_list.getCastedLeader<MultiSlaterDetBase>();
  for (size_t i = 0; i < sposets_.size(); ++i)
  {
    auto& phi_leader = *msd_leader.sposets_[i];
    RefVectorWithLeader<SPOSet> phi_list(phi_leader);
    phi_list.reserve(wfc_list.size());
    for (WaveFunctionComponent& wfc : wfc_list)
    {
      auto& msd = static_cast<MultiSlaterDetBase&>(wfc);
      phi_list.push_back(*msd.sposets_[i]);
    }
    phi_leader.releaseResource(collection, phi_list);
  }
}
} // namespace qmcplusplus
