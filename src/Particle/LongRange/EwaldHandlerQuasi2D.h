//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2022 QMCPACK developers.
//
// File developed by: Jeongnim Kim, jeongnim.kim@gmail.com, University of Illinois at Urbana-Champaign
//                    Jeremy McMinnis, jmcminis@gmail.com, University of Illinois at Urbana-Champaign
//                    Mark A. Berrill, berrillma@ornl.gov, Oak Ridge National Laboratory
//                    Yubo "Paul" Yang, yubo.paul.yang@gmail.com, CCQ @ Flatiron
//
// File created by: Jeongnim Kim, jeongnim.kim@gmail.com, University of Illinois at Urbana-Champaign
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_EWALD_QUASI2D_HANDLER_H
#define QMCPLUSPLUS_EWALD_QUASI2D_HANDLER_H

#include "Particle/LongRange/LRHandlerBase.h"

namespace qmcplusplus
{
/* LR breakup for the standard Ewald method in quasi-2D (slab geometry)
 */
class EwaldHandlerQuasi2D : public LRHandlerBase
{
public:
  EwaldHandlerQuasi2D(ParticleSet& ref, RealType kc_in=-1.0);

  // copy constructor
  LRHandlerBase* makeClone(ParticleSet& ref) const override { return new EwaldHandlerQuasi2D(*this); }

  // short-range part
  inline RealType evaluate(RealType r, RealType rinv) const override { return erfc(alpha*r) * rinv; }
  inline RealType evaluateLR_r0() const override { return 2.0 * alpha / std::sqrt(M_PI); }

  // long-range part
  inline RealType evaluateLR(RealType r) const override { return erf(alpha*r) / r; }
  inline RealType evaluateSR_k0() const override { return slab_vsr_k0(0)/area; }
  void fillFk(const KContainer& KList);

  // z-dependent long-range part
  RealType evaluate_slab_r0(const std::vector<int>& kshell) const override;
  RealType evaluate_slab(const Lattice& lrbox,
                          const KContainer& klists,
                          const VectorSoaContainer<RealType, OHMMS_DIM>& dr,
                          size_t n_pairs,
                          const RealType* restrict charges,
                          PhaseFactors1D<OHMMS_DIM, 64, RealType>& phase1d) const override;

  // begin required overrides
  inline RealType srDf(RealType r, RealType rinv) const override
  {
    throw std::runtime_error("Quasi2D Ewald sr derivative not implemented");
  }
  inline RealType lrDf(RealType r) const override
  {
    throw std::runtime_error("Quasi2D Ewald lr derivative not implemented");
  }
  virtual RealType evaluate_vlr_k(RealType k) const override
  {
    throw std::runtime_error("Quasi2D Ewald vlr_k not implemented");
  }
  void initBreakup(ParticleSet& ref) override {}
  void Breakup(ParticleSet& ref, RealType rs_in) override { initBreakup(ref); }
  // overrides end
private:
  RealType alpha;
  RealType area;
  ///store |k|
  std::vector<RealType> kmags;
  // f(z, k) = e^{z k} erfc(k/(2\alpha)+\alpha*z)
  RealType slabFunc(RealType z, RealType k) const;
  // log( f(z, k) )
  RealType slabLogf(RealType z, RealType k) const;
  RealType slab_vsr_k0(RealType z) const;
};
} // qmcplusplus
#endif
