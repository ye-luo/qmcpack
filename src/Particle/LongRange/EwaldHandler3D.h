//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2020 QMCPACK developers.
//
// File developed by: Raymond Clay III, j.k.rofling@gmail.com, Lawrence Livermore National Laboratory
//
// File created by: Raymond Clay III, j.k.rofling@gmail.com, Lawrence Livermore National Laboratory
//////////////////////////////////////////////////////////////////////////////////////


/** @file LRHandlerTemp.h
 * @brief Define a LRHandler with two template parameters
 */
#ifndef QMCPLUSPLUS_EWALD_HANLDER3D_H
#define QMCPLUSPLUS_EWALD_HANLDER3D_H

#include "LongRange/LRHandlerBase.h"

namespace qmcplusplus
{
/* LR breakup for the standard Ewald method in 3D
 *
 */
class EwaldHandler3D : public LRHandlerBase
{
public:
  ///type of supercell
  int SuperCellEnum;
  /// Related to the Gaussian width: \f$ v_l = v(r)erf(\sigma r)\f$
  RealType Sigma;
  ///Volume of the supercell
  RealType Volume;
  ///Area of the supercell: always z is the slab direction
  RealType Area;

  TinyVector<RealType, 4> PreFactors;
  ///store |k|
  std::vector<RealType> kMag;
  /// Constructor
  EwaldHandler3D(ParticleSet& ref, RealType kc_in = -1.0) : LRHandlerBase(kc_in)
  {
    LRHandlerBase::ClassName = "EwaldHandler3D";
    Sigma = LR_kc = ref.getLattice().LR_kc;
  }

  /** "copy" constructor
   * @param aLR LRHandlerTemp
   * @param ref Particleset
   *
   * Copy the content of aLR
   * References to ParticleSet or ParticleLayoutout_t are not copied.
   */
  EwaldHandler3D(const EwaldHandler3D& aLR, ParticleSet& ref);

  LRHandlerBase* makeClone(ParticleSet& ref) const override { return new EwaldHandler3D(*this, ref); }

  void initBreakup(ParticleSet& ref) override;

  void Breakup(ParticleSet& ref, RealType rs_in) override { initBreakup(ref); }

  inline RealType evaluate(RealType r, RealType rinv) const override { return erfc(r * Sigma) * rinv; }

  /** evaluate the contribution from the long-range part for for spline
   */
  inline RealType evaluateLR(RealType r) const override { return erf(r * Sigma) / r; }

  inline RealType evaluateSR_k0() const override
  {
    RealType v0 = M_PI / Sigma / Sigma / Volume;
    return v0;
  }

  RealType evaluate_vlr_k(RealType k) const override;

  RealType evaluateLR_r0() const override { return 2.0 * Sigma / std::sqrt(M_PI); }

  /**  evaluate the first derivative of the short range part at r
   *
   * @param r  radius
   * @param rinv 1/r
   */
  inline RealType srDf(RealType r, RealType rinv) const override
  {
    return -2.0 * Sigma * std::exp(-Sigma * Sigma * r * r) / (std::sqrt(M_PI) * r) - erfc(Sigma * r) * rinv * rinv;
  }

  /**  evaluate the first derivative of the long range part (in real space) at r
   *
   * @param r  radius
   */
  inline RealType lrDf(RealType r) const override
  {
    RealType rinv = 1.0 / r;
    return 2.0 * Sigma * std::exp(-Sigma * Sigma * r * r) / (std::sqrt(M_PI) * r) - erf(Sigma * r) * rinv * rinv;
  }

  void fillFk(const KContainer& KList);

  void fillYkgstrain(const KContainer& KList)
  {
    Fkgstrain.resize(KList.getKptsCart().size());
    const std::vector<int>& kshell(KList.getKShell());
    MaxKshell = kshell.size() - 1;
    const auto& ksq = KList.getKSQ();
    for (int ks = 0, ki = 0; ks < MaxKshell; ks++)
    {
      RealType uk = evalYkgstrain(std::sqrt(ksq[ki]));
      while (ki < kshell[ks + 1] && ki < Fkgstrain.size())
        Fkgstrain[ki++] = uk;
    }
  }

  void filldFk_dk(const KContainer& KList)
  {
    const auto& kpts_cart = KList.getKptsCart();
    dFk_dstrain.resize(kpts_cart.size());
    const auto& ksq = KList.getKSQ();
    for (int ki = 0; ki < dFk_dstrain.size(); ki++)
    {
      dFk_dstrain[ki] = evaluateLR_dstrain(kpts_cart[ki], std::sqrt(ksq[ki]));
    }
  }

  //This returns the stress derivative of Fk, except for the explicit volume dependence.  The explicit volume dependence is factored away into V.
  inline SymTensor<RealType, OHMMS_DIM> evaluateLR_dstrain(TinyVector<RealType, OHMMS_DIM> k,
                                                            RealType kmag) const override
  {
    SymTensor<RealType, OHMMS_DIM> deriv_tensor = 0;

    for (int dim1 = 0; dim1 < OHMMS_DIM; dim1++)
      for (int dim2 = dim1; dim2 < OHMMS_DIM; dim2++)
      {
        deriv_tensor(dim1, dim2) =
            -evaldYkgstrain(kmag) * k[dim1] * k[dim2] / kmag; //- evaldFk_dk(kmag)*k[dim1]*k[dim2]/kmag ;

        if (dim1 == dim2)
          deriv_tensor(dim1, dim2) -= evalYkgstrain(kmag); //+ derivconst;
      }


    return deriv_tensor;
  }


  inline SymTensor<RealType, OHMMS_DIM> evaluateSR_dstrain(TinyVector<RealType, OHMMS_DIM> r,
                                                            RealType rmag) const override
  {
    SymTensor<RealType, OHMMS_DIM> deriv_tensor = 0;

    RealType Sr_r = srDf(rmag, 1.0 / RealType(rmag)) / RealType(rmag);

    for (int dim1 = 0; dim1 < OHMMS_DIM; dim1++)
    {
      for (int dim2 = dim1; dim2 < OHMMS_DIM; dim2++)
      {
        deriv_tensor(dim1, dim2) = r[dim1] * r[dim2] * Sr_r;
      }
    }

    return deriv_tensor;
  }

  inline SymTensor<RealType, OHMMS_DIM> evaluateSR_k0_dstrain() const override
  {
    RealType v0 = -M_PI / Sigma / Sigma / Volume;
    SymTensor<RealType, OHMMS_DIM> stress;
    for (int i = 0; i < OHMMS_DIM; i++)
      stress(i, i) = v0;

    return stress;
  }

  inline RealType evaluateLR_r0_dstrain(int i, int j) const { return 0.0; }

  inline SymTensor<RealType, OHMMS_DIM> evaluateLR_r0_dstrain() const override
  {
    SymTensor<RealType, OHMMS_DIM> stress;
    return stress;
  }

private:
  inline RealType evalYkgstrain(RealType k) const
  {
    RealType norm  = 4.0 * M_PI / Volume;
    RealType denom = 4.0 * Sigma * Sigma;
    RealType k2    = k * k;
    return norm * std::exp(-k2 / denom) / k2;
  }

  inline RealType evaldYkgstrain(RealType k) const
  {
    RealType norm   = 4.0 * M_PI / Volume;
    RealType denom  = 4.0 * Sigma * Sigma;
    RealType sigma2 = Sigma * Sigma;
    RealType k2     = k * k;
    return -norm * std::exp(-k2 / denom) * (denom + k2) / (k * k2 * 2.0 * sigma2);
  }
};
} // namespace qmcplusplus
#endif
